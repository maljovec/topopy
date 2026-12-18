#include "MergeTree.h"
#include "UnionFind.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <set>
#include <utility>
#include <vector>

template <typename T>
MergeTree<T>::MergeTree(std::vector<T> &Xin, std::vector<T> &yin,
                        std::map<int, std::set<int>> &neighborhoods)
{
  const int M = Xin.size() / yin.size();
  const int N = yin.size();

  X = std::vector<std::vector<T>>(M, std::vector<T>(N, 0));
  for (int n = 0; n < N; n++)
  {
    for (int m = 0; m < M; m++)
    {
      X[m][n] = Xin[(n * M) + m];
    }
  }
  y = yin;

  neighbors = neighborhoods;

  std::vector<int> sortedIndices(N);
  for (int i = 0; i < N; i++)
  {
    sortedIndices[i] = i;
  }

  std::stable_sort(sortedIndices.begin(), sortedIndices.end(),
                   [this](int left, int right) { return y[left] < y[right]; });

  UnionFind components;
  for (int i = 0; i < N; i++)
  {
    components.MakeSet(i);
  }

  // This will map the arbitrary representative used by the union-find to the
  // actual next node to be merged from that connected component
  std::map<int, int> rep_to_node;

  std::map<int, std::vector<int>> augmentedEdgesToLowerNode;

  // Walk the sorted vertices
  for (int i = 0; i < N; i++)
  {
    const int idx = sortedIndices[i];
    std::set<int> lowerComponents;

    // Look at each neighbor
    for (auto it = neighbors[idx].begin(); it != neighbors[idx].end(); it++)
    {
      const int k = *it;
      if (y[k] < y[idx])
      {
        lowerComponents.insert(components.Find(k));
      }
    }
    // A new connected component is born
    if (lowerComponents.empty())
    {
      nodes[idx] = y[idx];

      // Update this new component to see the minimum as its representative
      rep_to_node[components.Find(idx)] = idx;
    }
    // Two or more connected components are merged
    else if (lowerComponents.size() > 1)
    {
      nodes[idx] = y[idx];

      for (int rep : lowerComponents)
      {
        const int idx2 = rep_to_node[rep];

        const std::pair<int, int> newEdge = std::make_pair(idx2, idx);
        edges.insert(newEdge);
        if (augmentedEdgesToLowerNode.find(idx2) !=
            augmentedEdgesToLowerNode.end())
        {
          augmentedEdges[newEdge] = augmentedEdgesToLowerNode[idx2];
        }

        // Merge
        components.Union(rep, idx);

        // Update the new connected component to point to the saddle
        rep = components.Find(rep);
        rep_to_node[rep] = idx;
      }
    }
    // This point is regular, merge it with its lower component
    else
    {
      const int rep = *lowerComponents.begin();
      components.Union(rep, idx);
      const int idx2 = rep_to_node[rep];
      augmentedEdgesToLowerNode[idx2].push_back(idx);
    }
  }

  root = sortedIndices[N - 1];
  const int treeTopIdx = rep_to_node[components.Find(root)];
  nodes[root] = y[root];

  const std::pair<int, int> newEdge = std::make_pair(treeTopIdx, root);
  edges.insert(std::make_pair(treeTopIdx, root));
  if (augmentedEdgesToLowerNode.find(treeTopIdx) !=
      augmentedEdgesToLowerNode.end())
  {
    augmentedEdges[newEdge] = augmentedEdgesToLowerNode[treeTopIdx];
  }
}

template <typename T>
std::map<int, T> MergeTree<T>::Nodes()
{
  return nodes;
}

template <typename T>
int MergeTree<T>::Root()
{
  return root;
}

template <typename T>
std::set<std::pair<int, int>> MergeTree<T>::Edges()
{
  return edges;
}

template <typename T>
std::map<std::pair<int, int>, std::vector<int>> MergeTree<T>::AugmentedEdges()
{
  return augmentedEdges;
}

template class MergeTree<double>;
template class MergeTree<float>;
