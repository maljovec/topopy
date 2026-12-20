import logging
import operator
import time
import warnings
from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt

from .MergeTree import MergeTree
from .TopologicalObject import Graph, TopologicalObject

logger = logging.getLogger(__name__)


class ContourTree(TopologicalObject):
    """A class for computing a contour tree from two merge trees


    Parameters
    ----------
    graph : nglpy.Graph
        A graph object used for determining neighborhoods in gradient estimation
    normalization : str
        An optional string specifying whether the inputs/output should be
        scaled before computing. Currently, two modes are supported 'zscore'
        and 'feature'. 'zscore' will ensure the data has a mean of zero and a
        standard deviation of 1 by subtracting the mean and dividing by the
        variance. 'feature' scales the data into the unit hypercube.
    aggregator : str
        An optional string that specifies what type of aggregation to do when
        duplicates are found in the domain space. Default value is None meaning
        the code will error if duplicates are identified. The unique points
        keep the order in which they first appear in the input, and after
        ``build``, ``unique_index[i]`` is the index of input row ``i`` among them.
    debug : bool, optional
        Deprecated and ignored. Build steps and their durations are logged at
        DEBUG on the ``topopy`` loggers instead.
    short_circuit : bool
        An optional boolean flag for whether the contour tree should be short
        circuited. Enabling this will speed up the processing by bypassing the
        fully augmented search and only focusing on partially augmented split
        and join trees

    """

    def __init__(
        self,
        graph: Graph | None = None,
        normalization: str | None = None,
        aggregator: str | Callable[[npt.NDArray[Any]], Any] | None = None,
        debug: bool | None = None,
        short_circuit: bool = True,
    ) -> None:
        super().__init__(
            graph=graph,
            normalization=normalization,
            aggregator=aggregator,
            debug=debug,
        )
        self.short_circuit = short_circuit

    def reset(self) -> None:
        """Empties all internal storage containers


        Returns
        -------
        None

        """
        super().reset()
        self.edges = []
        self.augmentedEdges = {}
        self.sortedNodes = []
        self.branches = set()
        self.superNodes = []
        self.superArcs = []
        self._rank = np.array([], dtype=np.float64)

    def build(
        self,
        X: npt.NDArray[Any] | None,
        Y: npt.NDArray[Any] | None,
    ) -> None:
        """Assigns data to this object and builds the Contour Tree

        Uses an internal graph given in the constructor to build a contour tree
        on the passed in data.

        Parameters
        ----------
        X : np.ndarray
            An m-by-n array of values specifying m n-dimensional samples
        Y : np.array
            An m vector of values specifying the output responses corresponding
            to the m samples specified by X

        Returns
        -------
        None

        """
        super().build(X, Y)

        # Each point's place in the order by value, then index. Sweeping these
        # distinct ranks instead of the values gives the join and split trees
        # the same total order, which ties would otherwise break inconsistently
        order = np.lexsort((np.arange(len(self.Y)), self.Y))
        self._rank = np.empty(len(order), dtype=np.float64)
        self._rank[order] = np.arange(len(order))

        # Build the join and split trees that we will merge into the
        # contour tree
        joinTree = MergeTree()
        splitTree = MergeTree()

        joinTree._build_for_contour_tree(self, True)
        splitTree._build_for_contour_tree(self, False)

        self.augmentedEdges = dict(joinTree.augmentedEdges)
        self.augmentedEdges.update(dict(splitTree.augmentedEdges))

        if self.short_circuit:
            jt = self._construct_nx_tree(joinTree, splitTree)
            st = self._construct_nx_tree(splitTree, joinTree)
        else:
            jt = self._construct_nx_tree(joinTree)
            st = self._construct_nx_tree(splitTree)

        self._merge_trees(jt, st)

        # Now we have a fully augmented contour tree stored in nodes and
        # edges The rest is some convenience stuff for querying later

        self._identifyBranches()
        self._identifySuperGraph()

        start = time.perf_counter()

        self.sortedNodes = sorted(enumerate(self.Y), key=operator.itemgetter(1))

        logger.debug("Sorting Nodes: %.3f s", time.perf_counter() - start)

    def _identifyBranches(self) -> None:
        """A helper function for determining all of the branches in the
        tree. This should be called after the tree has been fully
        constructed and its nodes and edges are populated.
        """

        start = time.perf_counter()

        seen = set()
        self.branches = set()

        # Find all of the branching nodes in the tree, degree > 1
        # That is, they appear in more than one edge
        for e1, e2 in self.edges:
            if e1 not in seen:
                seen.add(e1)
            else:
                self.branches.add(e1)

            if e2 not in seen:
                seen.add(e2)
            else:
                self.branches.add(e2)

        logger.debug("Identifying branches: %.3f s", time.perf_counter() - start)

    def _identifySuperGraph(self) -> None:
        """A helper function for determining the condensed
        representation of the tree. That is, one that does not hold
        all of the internal nodes of the graph. The results will be
        stored in ContourTree.superNodes and ContourTree.superArcs.
        These two can be used to potentially speed up queries by
        limiting the searching on the graph to only nodes on these
        super arcs.
        """

        start = time.perf_counter()

        G = nx.DiGraph()
        G.add_edges_from(self.edges)

        if self.short_circuit:
            self.superNodes = G.nodes()
            self.superArcs = G.edges()
            # There should be a way to populate this from the data we
            # have...
            return

        self.augmentedEdges = {}
        N = len(self.Y)
        processed = np.zeros(N)
        for node in range(N):
            # We can short circuit this here, since some of the nodes
            # will be handled within the while loops below.
            if processed[node]:
                continue

            # Loop through each internal node (see if below for
            # determining what is internal), trace up and down to a
            # node's first non-internal node in either direction
            # removing all of the internal nodes and pushing them into a
            # list. This list (removedNodes) will be put into a
            # dictionary keyed on the endpoints of the final super arc.
            if G.in_degree(node) == 1 and G.out_degree(node) == 1:
                # The sorted list of nodes that will be condensed by
                # this super arc
                removedNodes = []

                # Trace down to a non-internal node

                lower_link = next(iter(G.in_edges(node)))[0]
                while G.in_degree(lower_link) == 1 and G.out_degree(lower_link) == 1:
                    new_lower_link = next(iter(G.in_edges(lower_link)))[0]
                    G.add_edge(new_lower_link, node)
                    G.remove_node(lower_link)
                    removedNodes.append(lower_link)
                    lower_link = new_lower_link

                removedNodes.reverse()
                removedNodes.append(node)

                # Trace up to a non-internal node
                upper_link = next(iter(G.out_edges(node)))[1]
                while G.in_degree(upper_link) == 1 and G.out_degree(upper_link) == 1:
                    new_upper_link = next(iter(G.out_edges(upper_link)))[1]
                    G.add_edge(node, new_upper_link)
                    G.remove_node(upper_link)
                    removedNodes.append(upper_link)
                    upper_link = new_upper_link

                G.add_edge(lower_link, upper_link)
                G.remove_node(node)

                self.augmentedEdges[(lower_link, upper_link)] = removedNodes

                # This is to help speed up the process by skipping nodes
                # we have already condensed, and to prevent us from not
                # being able to find nodes that have already been
                # removed.
                processed[removedNodes] = 1

        self.superNodes = G.nodes()
        self.superArcs = G.edges()

        logger.debug("Condensing Graph: %.3f s", time.perf_counter() - start)

    def get_seeds(self, threshold: float) -> list[int]:
        """Returns a list of seed points for isosurface extraction given a
        threshold value

        Parameters
        ----------
        threshold : float
            The isovalue for which we want to identify seed points for
            isosurface extraction

        Returns
        -------
        list of int
            Two indices into the data held by this object for each connected
            component of the isosurface defined by the given threshold value,
            flattened into one list. For a component crossing a super arc,
            they are the arc's last point below the threshold and the first
            point at or above it. For a super node lying exactly on the
            threshold, its component is given by the node's index twice.

        """
        seeds = []
        for e1, e2 in self.superArcs:
            # Because we did some extra work in _merge_trees, we can
            # safely assume e1 is lower than e2
            if self.Y[e1] < threshold < self.Y[e2]:
                if (e1, e2) in self.augmentedEdges:
                    # These should be sorted
                    edgeList = self.augmentedEdges[(e1, e2)]
                elif (e2, e1) in self.augmentedEdges:
                    # These should be reverse sorted
                    edgeList = list(reversed(self.augmentedEdges[(e2, e1)]))
                else:
                    # The arc has no points inside it
                    edgeList = []

                startNode = e1
                for endNode in [*edgeList, e2]:
                    if self.Y[endNode] >= threshold:
                        # Stop when you find the first point above the
                        # threshold
                        break
                    startNode = endNode

                seeds.append(startNode)
                seeds.append(endNode)

        # A node on the threshold is a single contour, however many arcs meet
        # there
        for node in self.superNodes:
            if self.Y[node] == threshold:
                seeds.extend((node, node))
        return seeds

    def _construct_nx_tree(
        self, thisTree: MergeTree, thatTree: MergeTree | None = None
    ) -> nx.DiGraph:
        """A function for creating networkx instances that can be used
        more efficiently for graph manipulation than the MergeTree
        class.
        @ In, thisTree, a MergeTree instance for which we will
            construct a networkx graph
        @ In, thatTree, a MergeTree instance optionally used to
            speed up the processing by bypassing the fully augmented
            search and only focusing on the partially augmented
            split and join trees
        @ Out, nxTree, a networkx.Graph instance matching the
            details of the input tree.
        """
        start = time.perf_counter()

        nxTree = nx.DiGraph()
        # Merge tree edges are a set; sort them so node order, and with it the
        # order of this contour tree's edges, does not depend on set iteration
        nxTree.add_edges_from(sorted(thisTree.edges))

        nodesOfThatTree = []
        if thatTree is not None:
            nodesOfThatTree = thatTree.nodes.keys()

        # Fully or partially augment the join tree
        for (superNode, _), nodes in thisTree.augmentedEdges.items():
            superNodeEdge = list(nxTree.out_edges(superNode))
            if len(superNodeEdge) > 1:
                warnings.warn(
                    f"The supernode {superNode} should have only a single "
                    "emanating edge. Merge tree is invalidly "
                    "structured",
                    stacklevel=2,
                )
            endNode = superNodeEdge[0][1]
            startNode = superNode
            nxTree.remove_edge(startNode, endNode)
            for node in nodes:
                if thatTree is None or node in nodesOfThatTree:
                    nxTree.add_edge(startNode, node)
                    startNode = node

            # Make sure this is not the root node trying to connect to
            # itself
            if startNode != endNode:
                nxTree.add_edge(startNode, endNode)

        logger.debug("Networkx Tree construction: %.3f s", time.perf_counter() - start)

        return nxTree

    def _merge_trees(self, jt: nx.DiGraph, st: nx.DiGraph) -> None:
        """Merges the join and split trees into this contour tree's edges,
        following Carr, Snoeyink and Axen: a leaf of either tree that is not a
        branch in the other is an extremum of what remains, so its arc is a
        contour tree arc. Removing it can expose new leaves in either tree, so
        leaves are taken from both until the trees are used up.
        @ In, jt, a networkx.DiGraph of the join tree, with every edge pointing
            from a leaf toward the root
        @ In, st, a networkx.DiGraph of the split tree, likewise
        @ Out, None
        """
        start = time.perf_counter()

        def is_leaf(v: int, thisTree: nx.DiGraph, thatTree: nx.DiGraph) -> bool:
            return thisTree.in_degree(v) == 0 and thatTree.in_degree(v) < 2

        candidates = list(jt.nodes())
        while candidates:
            v = candidates.pop()
            if v not in jt or len(jt) < 2:
                continue
            if is_leaf(v, jt, st):
                thisTree, thatTree = jt, st
            elif is_leaf(v, st, jt):
                thisTree, thatTree = st, jt
            else:
                continue

            # Take the leaf and its edge out of this tree and place it on the
            # contour tree, pointing from the lower vertex to the upper one
            (parent,) = thisTree.successors(v)
            if self._rank[v] < self._rank[parent]:
                self.edges.append((v, parent))
            else:
                self.edges.append((parent, v))
            thisTree.remove_node(v)

            # Suppress the node in the other tree, gluing the portions above
            # and below it back together
            below = next(iter(thatTree.predecessors(v)), None)
            above = next(iter(thatTree.successors(v)), None)
            if below is not None and above is not None:
                thatTree.add_edge(below, above)
            thatTree.remove_node(v)

            # Only these vertices lost an edge, so only they can have become
            # leaves
            candidates.append(parent)
            if above is not None:
                candidates.append(above)

        logger.debug("Processing Tree: %.3f s", time.perf_counter() - start)
