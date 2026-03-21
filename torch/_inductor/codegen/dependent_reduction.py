# mypy: allow-untyped-defs
"""
Dependent reduction fusion within a kernel, e.g. softmax.

Homomorphic Transformations: a system to analyze data dependency between two
reductions. If the operations between them are homomorphic (like exp between
add and mul), the graph can be rewritten to eliminate the dependency.

The ReductionDependency.capture method identifies potential dependent reduction
fusion opportunities, and if the dependency can be eliminated, prepares a
"glue function" that rewrites the IR during the fusion process in the scheduler.

Softmax Fusion: a key target/usecase. By fusing the max and sum reductions,
a single, highly efficient online softmax kernel is generated.
"""

from __future__ import annotations

import collections
import copy
import functools
import itertools
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union

import sympy

import torch
import torch._logging
from torch import fx
from torch.utils._ordered_set import OrderedSet

from .. import ir, scheduler
from ..dependencies import Dep, MemoryDep, WeakDep
from ..ops_handler import ReductionType
from ..scheduler import (
    BaseSchedulerNode,
    FusedSchedulerNode,
    SchedulerNode,
)
from ..utils import sympy_product
from ..virtualized import ops, V

from .triton import TritonKernel, TritonKernelOverrides, TritonCSEVariable

# add 'fusion' to comma-separated TORCH_LOG to enable
fusion_log = torch._logging.getArtifactLogger("torch._inductor", "fusion")

# Max possible block size for reduction.
# A reduction dimension of size no more than this can be iterated within one
# block, which eliminates a level of loop and enables more fusion opportunity.
TRITON_MAX_RBLOCK = 256


########
# Graph patterns: disable scaled softmax pattern and add div-bmm patterns
########

def _disable_scaled_softmax_pattern():
    """
    The pattern replacement aims to improve numerical stability for scaling
    but prevents fusion. Disable it since dependent reduction fusion handles
    softmax directly.
    """
    from ..fx_passes import joint_graph
    p = joint_graph._partial_softmax_pattern(torch.ops.aten.mul.Tensor)
    for (op, target), entries in joint_graph.pass_patterns[1].patterns.items():
        for entry in entries:
            if repr(p) == repr(entry.pattern):
                entries.clear()
                return


def _register_div_bmm_patterns():
    """Register patterns that reorder div-bmm to bmm-div for better fusion."""
    from ..fx_passes import joint_graph
    from ..pattern_matcher import (
        CallFunction,
        Arg,
        KeywordArg,
        MULTIPLE,
        Match,
        register_graph_pattern,
    )
    aten = torch.ops.aten

    # div(sum_result, ...) @ b -> bmm(a, b) / denom
    @register_graph_pattern(
        CallFunction(aten.bmm,
            CallFunction(aten.div, KeywordArg("a"), KeywordArg("denom"), _users=MULTIPLE),
            KeywordArg("b"),
        ),
        pass_dict=joint_graph.pass_patterns[1],
        extra_check=lambda match: isinstance(match.kwargs["denom"], fx.Node) and (
            match.kwargs["denom"].target == aten.sum.dim_IntList
        ),
    )
    def div_bmm_handler(match: Match, *, a, b, denom):
        fusion_log.debug("div-bmm pattern matched")
        def repl(a, b, denom):
            return torch.bmm(a, b) / denom
        match.replace_by_example(repl, [a, b, denom])

    # div(a, denom).expand(...).view(...) @ b -> bmm(a.expand.view, b) / denom
    @register_graph_pattern(
        CallFunction(aten.bmm,
            CallFunction(aten.view,
                CallFunction(aten.expand,
                    CallFunction(aten.div, KeywordArg("a"), KeywordArg("denom"), _users=MULTIPLE),
                    KeywordArg("expand_sizes"),
                ),
                KeywordArg("view_shape"),
            ),
            KeywordArg("b"),
        ),
        pass_dict=joint_graph.pass_patterns[1],
        extra_check=lambda match: isinstance(match.kwargs["denom"], fx.Node) and (
            match.kwargs["denom"].target == aten.sum.dim_IntList
        ),
    )
    def div_expand_view_bmm_handler(match: Match, *, a, b, denom, expand_sizes, view_shape):
        fusion_log.debug("div-expand-view-bmm pattern matched")
        def repl(a, b, denom, expand_sizes, view_shape):
            return torch.bmm(a.expand(*expand_sizes).view(*view_shape), b) / denom.view(*view_shape[:-2], *denom.shape[-2:])
        match.replace_by_example(repl, [a, b, denom, expand_sizes, view_shape])


# Run pattern registration at import time
try:
    _disable_scaled_softmax_pattern()
    _register_div_bmm_patterns()
except Exception:
    pass  # patterns may not be available in all contexts


########
# Graph helpers
########

REDUCTION_TARGET = {"reduction", "reductionx"}


def find_unique_node(graph: fx.Graph, *, op, target) -> fx.Node:
    candidates = graph.find_nodes(op=op, target=target)
    assert len(candidates) == 1, f"{op, target} with multiple matches {candidates}"
    return next(iter(candidates))


def find_unique_reduction(graph: fx.Graph) -> fx.Node:
    """Find the unique reduction node in a graph.
    Supports custom reduction targets registered in REDUCTION_TARGET.
    """
    for rtarget in REDUCTION_TARGET:
        candidates = graph.find_nodes(op="call_method", target=rtarget)
        if not candidates:
            continue
        assert len(candidates) == 1, f"multiple {rtarget}: {candidates}"
        return next(iter(candidates))
    raise ValueError(f"no reduction node found ({REDUCTION_TARGET})")


def get_method_name(node: fx.Node):
    assert node.op == "call_method", f"{node.op=} {node.target=}"
    if node.target in REDUCTION_TARGET:
        return type_of_reduction(node)
    return node.graph._target_to_str(node.target)


def flatten_args(node: fx.Node):
    return tuple(
        itertools.chain.from_iterable(
            flatten_args(a) if a in node.all_input_nodes else (a,)
            for a in node.args
        )
    )


def name_of_index(get_index: fx.Node) -> str:
    return get_index.args[0]


def name_of_load(load: fx.Node) -> str:
    return load.args[1]


def name_of_store_reduction(store_reduction: fx.Node) -> str:
    return store_reduction.args[1]


def reduction_to_store(store_reduction: fx.Node) -> fx.Node:
    return store_reduction.args[3]


def type_of_reduction(reduction: fx.Node) -> ReductionType:
    return reduction.args[3]


########
# DAG tracing
########

def trace_dag_with_sink(
    sink: fx.Node, frontier: OrderedSet[fx.Node]
) -> OrderedSet[fx.Node]:
    """
    If there is a DAG with `frontier` as sources and `sink` as the only
    sink node, return the nodes in the DAG. Otherwise, return empty set.
    """
    if not frontier:
        return frontier
    extension = OrderedSet()
    for src in frontier:
        if src is sink:
            continue
        if not src.users:
            return OrderedSet()
        res = trace_dag_with_sink(sink, OrderedSet(src.users))
        if not res:
            return res
        extension |= res
    return frontier | extension


########
# Homomorphic Transformations
########

def homomorphic_transform(
    domain_node: fx.Node, hom_node: fx.Node, codomain_funcname: str
):
    """
    If `hom_node` is a homomorphism from (A, domain_op) to (B, codomain_op):
        hom(domain_op(a, b)) = codomain_op(hom(a), hom(b))
    Transform: domop-hom -> hom-codomop
    """
    codomain_node_args = [domain_node.args[0]]  # keep `ops` handler
    with domain_node.graph.inserting_before(domain_node):
        for domain_arg in domain_node.args[1:]:
            new_hom_node = hom_node.graph.node_copy(
                hom_node,
                arg_transform=lambda hom_arg: (
                    hom_arg if hom_arg in domain_node.args else domain_arg
                ),
            )
            codomain_node_args.append(new_hom_node)
    assert not domain_node.kwargs, NotImplementedError(
        f"TODO {domain_node.kwargs=}"
    )
    codomain_node_kwargs = domain_node.kwargs
    with hom_node.graph.inserting_after(hom_node):
        codomain_node = domain_node.graph.create_node(
            op=hom_node.op,
            target=codomain_funcname,
            args=tuple(codomain_node_args),
            kwargs=codomain_node_kwargs,
            type_expr=hom_node.type,
        )
        codomain_node.meta = copy.copy(domain_node.meta)
    hom_node.replace_all_uses_with(codomain_node)
    hom_node.graph.erase_node(hom_node)
    assert not domain_node.users, (
        f"domain operation has dependants {tuple(domain_node.users.keys())}"
    )
    domain_node.graph.erase_node(domain_node)
    return codomain_node


def inverse_homomorphic_transform(
    hom_node: fx.Node, codomain_node: fx.Node, domain_reduction_type: str
):
    """
    Inverse: hom-codomop -> domop-hom
    """
    domain_node_args = []
    for codomain_arg in codomain_node.args:
        to_dtype = None
        if getattr(codomain_arg, "target", "") == "to_dtype":
            to_dtype = codomain_arg
            codomain_arg = to_dtype.args[1]
        if codomain_arg == get_method_name(codomain_node):
            domain_node_args.append(domain_reduction_type)
            continue
        if codomain_arg is hom_node:
            if to_dtype:
                to_dtype.replace_input_with(hom_node, hom_node.args[1])
                domain_node_args.append(to_dtype)
                continue
            domain_node_args.append(hom_node.args[1])
            continue
        domain_node_args.append(codomain_arg)

    with hom_node.graph.inserting_before(codomain_node):
        domain_node = codomain_node.graph.create_node(
            op=codomain_node.op,
            target=codomain_node.target,
            args=tuple(domain_node_args),
            kwargs=codomain_node.kwargs,
            type_expr=hom_node.type,
        )
        domain_node.meta = copy.copy(codomain_node.meta)

    with domain_node.graph.inserting_after(domain_node):
        new_hom_node = codomain_node.graph.node_copy(
            hom_node,
            arg_transform=lambda x: (
                domain_node
                if x
                in [
                    arg.args[1] if getattr(arg, "target", "") == "to_dtype" else arg
                    for arg in domain_node.args[1:]
                ]
                else x
            ),
        )

    codomain_node.replace_all_uses_with(new_hom_node)
    codomain_node.graph.erase_node(codomain_node)
    assert not hom_node.users, (
        f"homomorphism has dependants {tuple(hom_node.users.keys())}"
    )
    hom_node.graph.erase_node(hom_node)
    return domain_node


# {(hom, domain_op): (codomain_op, hom, transform_fn)}
HOMOMORPHIC_TRANSFORMATIONS: Dict[
    Tuple[str, str], Tuple[str, str, Callable]
] = {
    ("exp", "add"): ("mul", "exp", homomorphic_transform),
    ("mul", "exp"): ("exp", "add", inverse_homomorphic_transform),
    ("exp", "sum"): ("prod", "exp", homomorphic_transform),
    ("prod", "exp"): ("exp", "sum", inverse_homomorphic_transform),
    ("exp", "neg"): ("recip", "exp", homomorphic_transform),
    ("recip", "exp"): ("exp", "neg", inverse_homomorphic_transform),
    ("exp", "sub"): ("truediv", "exp", homomorphic_transform),
    ("truediv", "exp"): ("exp", "sub", inverse_homomorphic_transform),
    ("log", "mul"): ("add", "log", homomorphic_transform),
    ("add", "log"): ("log", "mul", inverse_homomorphic_transform),
    ("log", "prod"): ("sum", "log", homomorphic_transform),
    ("sum", "log"): ("log", "prod", inverse_homomorphic_transform),
    ("log", "recip"): ("neg", "log", homomorphic_transform),
    ("neg", "log"): ("log", "recip", inverse_homomorphic_transform),
    ("log", "truediv"): ("sub", "log", homomorphic_transform),
    ("sub", "log"): ("log", "truediv", inverse_homomorphic_transform),
    ("neg", "add"): ("add", "neg", homomorphic_transform),
    ("add", "neg"): ("neg", "add", inverse_homomorphic_transform),
    ("mul", "add"): ("add", "mul", homomorphic_transform),
    ("add", "mul"): ("mul", "add", inverse_homomorphic_transform),
    ("truediv", "add"): ("add", "truediv", homomorphic_transform),
    ("add", "truediv"): ("truediv", "add", inverse_homomorphic_transform),
    ("truediv", "sum"): ("sum", "truediv", homomorphic_transform),
    ("sum", "truediv"): ("truediv", "sum", inverse_homomorphic_transform),
    ("truediv", "dot"): ("dot", "truediv", homomorphic_transform),
    ("dot", "truediv"): ("truediv", "dot", inverse_homomorphic_transform),
    ("recip", "mul"): ("mul", "recip", homomorphic_transform),
    ("mul", "recip"): ("recip", "mul", inverse_homomorphic_transform),
    ("pow", "mul"): ("mul", "pow", homomorphic_transform),
    ("mul", "pow"): ("pow", "mul", inverse_homomorphic_transform),
}

# `truediv` is the name used in ops_handler
INVERSE = {
    "add": "sub",
    "sub": "add",
    "mul": "truediv",
    "truediv": "mul",
}


########
# Hoisting
########

def try_hoist(node: fx.Node):
    """
    f: (R, g) -> (R, h) is a homomorphism such that f(g(a, b)) = h(f(a), f(b)).
    Given h and f, find g. Goal: hoist reductions.
    """
    pred_calls = [
        n
        for n in node.all_input_nodes
        if n.op == "call_method" and n.target != "load"
    ]
    if len(pred_calls) != 1:
        return False
    pred_call = pred_calls[0]
    if len(pred_call.users) != 1:
        return False
    arg_index = node.args.index(pred_call)

    # ad hoc fix
    if pred_call.target == "to_dtype":
        pred_call = pred_call.args[1]

    m2, m1 = get_method_name(node), get_method_name(pred_call)
    while (m2, m1) not in HOMOMORPHIC_TRANSFORMATIONS:
        if try_hoist(pred_call):
            new_pred_call = node.args[arg_index]
            assert len(new_pred_call.users) == 1 and (
                node in new_pred_call.users
            ), f"{new_pred_call.op=} {new_pred_call.target=} {new_pred_call.users=}"
            pred_call = new_pred_call
            if pred_call.target == "to_dtype":
                pred_call = pred_call.args[1]
            m1 = get_method_name(pred_call)
            continue
        return False

    n2, n1, transform = HOMOMORPHIC_TRANSFORMATIONS[m2, m1]
    return transform(pred_call, node, n2)


########
# Dependency analysis
########

def find_dep_store_load(anc_graph: fx.Graph, graph: fx.Graph, buf_map={}):
    """
    Identify dependent and non-dependent store/load pairs between
    an ancestor graph and a dependent graph.
    """
    dep_load = {}
    non_dep_loads = {}
    dep_store = {}
    non_dep_store = {}

    anc_reduction_stores = {
        name_of_store_reduction(sr): sr
        for sr in anc_graph.find_nodes(
            op="call_method", target="store_reduction", sort=True
        )
    }

    all_loads = collections.defaultdict(OrderedSet)
    for ld in graph.find_nodes(op="call_method", target="load", sort=True):
        all_loads[name_of_load(ld)].add(ld)
    all_loads = {k: tuple(v) for k, v in all_loads.items()}

    for st_name in anc_reduction_stores:
        ld_names = {st_name} if st_name not in buf_map else buf_map[st_name]
        for ld_name in ld_names:
            if ld_name in all_loads:
                assert (
                    len(all_loads[ld_name]) == 1
                ), f"multiple loads of {ld_name} {all_loads[ld_name]}"
                dep_load[ld_name] = next(iter(all_loads[ld_name]))
                dep_store[st_name] = anc_reduction_stores[st_name]
                continue
            non_dep_store[st_name] = anc_reduction_stores[st_name]

    for ld_name in all_loads:
        if ld_name not in dep_load:
            non_dep_loads[ld_name] = all_loads[ld_name]

    return dep_store, non_dep_store, dep_load, non_dep_loads


class Sympifier:
    def __init__(self, inner=None):
        self.bufs = {}
        self.args = {}

    def __getattr__(self, name):
        def op(*args, **kwargs):
            mock_fn = getattr(V.MockHandler(), name)
            mock_out = mock_fn(*args, **kwargs)
            res = sympy.sympify(mock_out, locals={**self.bufs, **self.args})
            return res

        return op

    def exp(self, x):
        return sympy.E**x

    def load(self, name: str, *_):
        s = sympy.Symbol(name)
        if name.startswith("buf"):
            self.bufs[name] = s
        if name.startswith("arg"):
            self.args[name] = s
        return s


class NodeRemapping(collections.UserDict):
    def __setitem__(self, src: fx.Node, dst: fx.Node):
        dst.meta["origin"] = src.meta.get("origin", src)
        super().__setitem__(src, dst)


def can_eliminate_reduction_dependency(
    graph: fx.Graph,
    anc_graph: fx.Graph,
    buf_map={},
    shared_reads=OrderedSet(),
):
    """
    Analyzes if the dependency between an ancestor reduction (anc_graph) and a
    dependent reduction (graph) can be eliminated through homomorphic transforms.

    Returns an fx.Graph for the update function if successful, False otherwise.
    """
    from ..loop_body import InterpreterShim

    (
        dependent_store,
        non_dependent_store,
        dependency_loads,
        non_dependency_loads,
    ) = find_dep_store_load(anc_graph, graph, buf_map)
    assert dependency_loads, "dependency not found"
    reduction: fx.Node = find_unique_reduction(graph)

    # 1. build dependency graph
    dependency_graph: fx.Graph = fx.Graph()
    dag_node_remapping = NodeRemapping()

    def arg_recursive_copy(arg: fx.Node):
        if arg not in dag_node_remapping:
            dag_node_remapping[arg] = dependency_graph.node_copy(
                arg, arg_transform=arg_recursive_copy
            )
        return dag_node_remapping[arg]

    def arg_as_placeholder(arg: fx.Node):
        if arg not in dag_node_remapping:
            with dependency_graph.inserting_after(
                next(iter(dependency_graph.nodes))
            ):
                dag_node_remapping[arg] = dependency_graph.placeholder(
                    "stale_partial_reduction", type_expr=arg.type
                )
        return dag_node_remapping[arg]

    for name, lds in non_dependency_loads.items():
        for ld in lds:
            dag_node_remapping[ld] = dependency_graph.node_copy(
                ld, arg_transform=arg_recursive_copy
            )

    for name, ld in dependency_loads.items():
        dag_nodes = trace_dag_with_sink(reduction, OrderedSet([ld]))
        if not dag_nodes:
            continue
        if ld.args[0] not in dag_node_remapping:
            dag_node_remapping[ld.args[0]] = dependency_graph.node_copy(
                ld.args[0]
            )
        dag_node_remapping[ld] = dependency_graph.create_node(
            op=ld.op,
            target=ld.target,
            args=(dag_node_remapping[ld.args[0]], name_of_load(ld)),
            type_expr=ld.type,
        )
        for node in dag_nodes:
            if node in dag_node_remapping:
                continue
            dag_node_remapping[node] = dependency_graph.node_copy(
                node, arg_transform=arg_as_placeholder
            )

    assert dag_node_remapping, f"no dependency path to {reduction} found"
    assert reduction in dag_node_remapping, (
        f"{reduction} not in {dag_node_remapping}"
    )
    output_handle = dependency_graph.output(dag_node_remapping[reduction])

    # 2. try hoist reduction to eliminate dependency
    reduction_ = dag_node_remapping[reduction]
    while reduction_ := try_hoist(reduction_):
        dag_nodes = trace_dag_with_sink(
            reduction_,
            OrderedSet(
                dag_node_remapping[ld] for ld in dependency_loads.values()
            ),
        )
        if not dag_nodes:
            break
    if not reduction_:
        return False

    # 3. trace dependency graph to formulate update function
    dag_nodes_from_ld = trace_dag_with_sink(
        output_handle,
        OrderedSet(
            dag_node_remapping[ld] for ld in dependency_loads.values()
        ),
    )
    dag_nodes_from_red = trace_dag_with_sink(
        output_handle, OrderedSet({reduction_})
    )
    dag_merge_to_output = dag_nodes_from_ld & dag_nodes_from_red
    merge_node = next(iter(dag_merge_to_output))

    arg_index, dep_index = 0, 0
    for i, arg in enumerate(merge_node.args):
        if arg in dag_nodes_from_red:
            arg_index = i
        if arg in dag_nodes_from_ld:
            dep_index = i
    assert arg_index and dep_index, f"{arg_index=} {dep_index=}"

    with dependency_graph.inserting_before(merge_node):

        def recursively_copy_pre_merge_ops(arg_node: fx.Node):
            assert arg_node.graph is dependency_graph
            if arg_node.op == "placeholder":
                return arg_node
            if arg_node.meta["origin"] in dependency_loads.values():
                name = name_of_load(arg_node.meta["origin"])
                return dependency_graph.create_node(
                    op="call_method",
                    target="load",
                    args=(arg_node.args[0], "stale_" + name),
                    type_expr=arg_node.type,
                )
            return dependency_graph.node_copy(
                arg_node, arg_transform=recursively_copy_pre_merge_ops
            )

        restored = merge_node.args[arg_index]
        for to_inverse in reversed(list(dag_merge_to_output)):
            if to_inverse == output_handle:
                continue
            target_to_inverse = get_method_name(to_inverse)
            if target_to_inverse not in INVERSE:
                return False
            inverse_target = INVERSE[target_to_inverse]
            restored = dependency_graph.create_node(
                op=to_inverse.op,
                target=inverse_target,
                args=tuple(
                    restored
                    if x in dag_nodes_from_red
                    else (
                        recursively_copy_pre_merge_ops(x)
                        if isinstance(x, fx.Node)
                        else x
                    )
                    for x in to_inverse.args
                ),
                kwargs=to_inverse.kwargs,
            )
        merge_node.replace_input_with(merge_node.args[arg_index], restored)

    with dependency_graph.inserting_before(reduction_):
        reduction_.replace_all_uses_with(
            dependency_graph.create_node(
                op="placeholder",
                target="",
                args=(reduction_.args[0],),
            )
        )
    for node in reversed(dependency_graph.nodes):
        if node.op != "output" and len(node.users) == 0:
            dependency_graph.erase_node(node)

    # simplify with sympy
    with V.set_ops_handler(Sympifier()):
        out = InterpreterShim(dependency_graph, submodules={}).run(
            V.get_ops_handler(), sympy.Symbol("localbuf")
        )
    simplified = sympy.simplify(out)
    if simplified != out:
        dependency_graph = sympy_expr_to_fx_graph(simplified)

    return dependency_graph


def sympy_expr_to_fx_graph(expr: sympy.Expr) -> fx.Graph:
    """
    Converts a Sympy expression into a torch.fx.Graph.
    """
    graph = fx.Graph()
    ops_node = graph.placeholder("ops")

    from functools import cache

    @cache
    def _build_recursive(sub_expr: sympy.Expr):
        if sub_expr.is_Symbol:
            if sub_expr.name == "localbuf":
                return graph.placeholder(sub_expr.name)
            return graph.call_method("load", (ops_node, sub_expr.name))

        if sub_expr.is_number:
            val = (
                float(sub_expr)
                if getattr(sub_expr, "is_Float", False)
                else int(sub_expr)
            )
            return val

        # handle sub and truediv
        if sub_expr.is_Add or sub_expr.is_MatAdd:
            minuend_terms = []
            subtrahend_terms = []
            for arg in sub_expr.args:
                if (arg.is_Mul or arg.is_MatMul) and sympy.Integer(-1) in arg.args:
                    args = list(arg.args)
                    args.remove(sympy.Integer(-1))
                    if len(args) == 1:
                        subtrahend_terms.append(args[0])
                    else:
                        subtrahend_terms.append(sympy.Mul(*args))
                else:
                    minuend_terms.append(arg)

            if subtrahend_terms:
                if not minuend_terms:
                    minuend_node = 0.0
                elif len(minuend_terms) == 1:
                    minuend_node = _build_recursive(minuend_terms[0])
                else:
                    minuend_node = _build_recursive(sympy.Mul(*minuend_terms))

                if len(subtrahend_terms) == 1:
                    subtrahend_node = _build_recursive(subtrahend_terms[0])
                else:
                    subtrahend_node = _build_recursive(
                        sympy.Mul(*subtrahend_terms)
                    )

                return graph.call_method(
                    "sub", (ops_node, minuend_node, subtrahend_node)
                )

        elif sub_expr.is_Mul or sub_expr.is_MatMul:
            numer_terms = []
            denom_terms = []
            for arg in sub_expr.args:
                if isinstance(arg, sympy.Pow) and arg.args[1].is_negative:
                    base, exp = arg.args
                    if exp == -1:
                        denom_terms.append(base)
                    else:
                        denom_terms.append(sympy.Pow(base, -exp))
                else:
                    numer_terms.append(arg)

            if denom_terms:
                if not numer_terms:
                    numer_node = 1.0
                elif len(numer_terms) == 1:
                    numer_node = _build_recursive(numer_terms[0])
                else:
                    numer_node = _build_recursive(sympy.Mul(*numer_terms))

                if len(denom_terms) == 1:
                    denom_node = _build_recursive(denom_terms[0])
                else:
                    denom_node = _build_recursive(sympy.Mul(*denom_terms))

                return graph.call_method(
                    "truediv", (ops_node, numer_node, denom_node)
                )

        op_func = sub_expr.func
        arg_nodes = tuple(_build_recursive(arg) for arg in sub_expr.args)

        if not arg_nodes:
            if hasattr(op_func, "identity"):
                return op_func.identity
            raise NotImplementedError(f"{type(sub_expr)=} {sub_expr}")

        target_name = op_func.__name__.lower()

        if len(arg_nodes) > 2 and issubclass(
            op_func, sympy.core.operations.AssocOp
        ):
            node = arg_nodes[0]
            for i in range(1, len(arg_nodes)):
                node = graph.call_method(
                    target_name, (ops_node, node, arg_nodes[i])
                )
            return node

        return graph.call_method(target_name, (ops_node,) + arg_nodes)

    result_node = _build_recursive(expr)
    assert isinstance(result_node, fx.Node), (
        f"graph output must be a fx.Node {type(result_node)=} {result_node}"
    )
    graph.output(result_node)
    graph.lint()
    return graph


########
# Fusion preparation
########

def prepare_fusion(
    dependency_graph: fx.Graph, graph: fx.Graph, anc_graph: fx.Graph
) -> None:
    dependent_store, non_dependent_store, dependency_loads, non_dependency_loads = (
        find_dep_store_load(anc_graph, graph)
    )

    anc_reduction = find_unique_reduction(anc_graph)
    anc_reduction.target = "reductionx"
    if "writeback_later" not in anc_reduction.kwargs:
        anc_reduction.kwargs = dict(
            **anc_reduction.kwargs, writeback_later=True, multilane=False
        )

    subgraphs = getattr(TritonKernelOverrides, "subgraphs", {})
    dependency_graph_id = len(subgraphs)
    subgraphs[dependency_graph_id] = dependency_graph
    setattr(TritonKernelOverrides, "subgraphs", subgraphs)

    reduction: fx.Node = find_unique_reduction(graph)
    reduction.target = "reductionx"
    assert "modification" not in reduction.kwargs, (
        f"existing reduction dependency: {reduction.kwargs['modification']}"
    )
    reduction.kwargs = dict(
        **reduction.kwargs,
        multilane=False,
        modification=(dependency_graph_id, dependency_loads),
    )


########
# ReductionDependency
########

class ReductionDependency:
    reduction_glue_functions: Dict[
        Tuple[SchedulerNode, SchedulerNode], Callable
    ] = {}

    @staticmethod
    def get_reduction_reads(
        node: BaseSchedulerNode, buf_map: Dict[str, set] = {}
    ) -> OrderedSet:
        """
        Recursively finds the ultimate Reduction nodes that a given node reads from.
        """
        reads = OrderedSet()
        for r in node.read_writes.reads:
            if not r.name.startswith("buf"):
                continue
            op = node.scheduler.name_to_buf[r.name].defining_op
            if op.is_reduction():
                reads.add(op.get_name())
                buf_map[r.name] = set([r.name])
                continue
            recursive_buf_map: Dict[str, set] = {}
            recursive_reads = ReductionDependency.get_reduction_reads(
                op, recursive_buf_map
            )
            if recursive_reads:
                reads |= recursive_reads
                for wr in recursive_buf_map:
                    if wr in buf_map:
                        buf_map[wr].add(r.name)
                        continue
                    buf_map[wr] = set([r.name])
            else:
                reads.add(op.get_name())
                buf_map[r.name] = set([r.name])
        return reads

    @staticmethod
    def capture(node1: BaseSchedulerNode, node2: SchedulerNode):
        buf_map = {}
        dep_ops = ReductionDependency.get_reduction_reads(node2, buf_map)
        anc_reds = OrderedSet(
            n.get_name() for n in node1.get_nodes() if n.is_reduction()
        )
        anc_names = anc_reds & dep_ops
        anc_nodes = [
            node1.scheduler.name_to_node[name] for name in anc_names
        ]
        for anc_node in anc_nodes:
            assert isinstance(anc_node, SchedulerNode), anc_node
            if (
                anc_node,
                node2,
            ) in ReductionDependency.reduction_glue_functions:
                continue
            if any(
                r not in ReductionDependency.get_reduction_reads(anc_node)
                for r in dep_ops
                if r != anc_node.get_name()
            ):
                continue
            dependency_graph = can_eliminate_reduction_dependency(
                node2._body.root_block.graph,
                anc_node._body.root_block.graph,
                buf_map=buf_map,
                shared_reads=node1.read_writes.reads & node2.read_writes.reads,
            )
            if dependency_graph:
                assert (node1, node2) not in ReductionDependency.reduction_glue_functions, (
                    "multiple dependencies"
                )
                ReductionDependency.reduction_glue_functions[node1, node2] = (
                    lambda: prepare_fusion(
                        dependency_graph,
                        node2._body.root_block.graph,
                        anc_node._body.root_block.graph,
                    )
                )
                fusion_log.debug(
                    "fuse %s %s with %s %s: dependent reduction",
                    node1.get_name(),
                    node1.group[1],
                    node2.get_name(),
                    node2.group[1],
                )


########
# Range compatibility for fusion
########

class _RangeMethods:
    @staticmethod
    def _mark_one_shot_range(
        node: SchedulerNode,
        prefix: sympy.Integer,
        range_size: sympy.Integer,
    ):
        """Annotates a dimension of a SchedulerNode as a "one-shot" range."""
        one_shot_ranges = getattr(node, "one_shot", {})
        one_shot_ranges[prefix] = range_size
        node.one_shot = one_shot_ranges

    @staticmethod
    def _ranges_fit_allow_one_shot(
        node1: BaseSchedulerNode, node2: SchedulerNode
    ) -> bool:
        """Check if two nodes can be fused by treating some dimensions of the
        larger node as "one-shot" tiles."""
        _, (numel1, rnumel1) = node1.group
        _, (numel2, rnumel2) = node2.group

        ranges2, _ = node2.get_ranges()
        accumulated = sympy.Integer(1)
        one_shot_ranges = []
        for i, r in enumerate(ranges2):
            if accumulated == numel1:
                if r > TRITON_MAX_RBLOCK:
                    return False
                one_shot_ranges.append((accumulated, r))
                continue
            accumulated *= r
            if accumulated > numel1:
                return False
        fusion_log.debug(
            "fuse %s %s with %s %s: one shot range",
            node1.get_name(),
            node1.group[1],
            node2.get_name(),
            node2.group[1],
        )
        for accumulated, r in one_shot_ranges:
            _RangeMethods._mark_one_shot_range(node2, accumulated, r)
        return True

    @staticmethod
    def ranges_fit(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Allow fusing nodes even if their iteration spaces don't perfectly match."""
        _, (numel1, rnumel1) = node1.group
        _, (numel2, rnumel2) = node2.group

        if numel1 == numel2:
            fusion_log.debug(
                "fuse %s %s with %s %s: same parallelism",
                node1.get_name(),
                node1.group[1],
                node2.get_name(),
                node2.group[1],
            )
            return True

        if numel1 > numel2:
            if numel1 == numel2 * rnumel2:
                return True
            return False

        assert numel1 < numel2
        if numel1 * rnumel1 == numel2 and rnumel2 == 1:
            return True
        if isinstance(node2, SchedulerNode):
            return _RangeMethods._ranges_fit_allow_one_shot(node1, node2)
        return False


@functools.lru_cache()
def _have_compatible_ranges(
    node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    assert (
        node1.get_operation_names() & node2.ancestors
    ), "this is the outer condition to fuse vertically"
    if not _RangeMethods.ranges_fit(node1, node2):
        return False
    fusion_log.debug(
        "fuse %s %s with %s %s: %s, %s",
        node1.get_name(),
        node1.group[1],
        node2.get_name(),
        node2.group[1],
        node1.group[1],
        node2.group[1],
    )
    return True
