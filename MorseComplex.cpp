#include "MorseComplex.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
/**
 * A union-find over point indices in which the caller picks the root of each
 * union, so that a set's root can stand for the whole set
 */
class Forest
{
public:
  explicit Forest(int count) : parent(count)
  {
    std::iota(parent.begin(), parent.end(), 0);
  }

  /** Returns the root of the set holding item */
  int Find(int item)
  {
    while (parent[item] != item)
    {
      // Path halving keeps later searches short
      parent[item] = parent[parent[item]];
      item = parent[item];
    }
    return item;
  }

  /** Joins the set holding item into the set holding onto, keeping the
   * latter's root */
  void Attach(int item, int onto) { parent[Find(item)] = Find(onto); }

private:
  std::vector<int> parent;
};
} // namespace

template <typename T>
int MorseComplex<T>::ascending(int index)
{
  return neighborFlow[index];
}

template <typename T>
void MorseComplex<T>::SteepestEdge()
{
  neighborFlow.assign(Size(), -1);

  // Store the gradient magnitude of each point's largest ascent so we can
  //  verify if the next neighbor represents a larger jump.
  std::vector<T> steepest(Size(), 0);

  // Offers target as the ascent of source along slope. The steeper
  //  ascent wins; on a tie the larger index wins, where a point with no
  //  ascent yet counts as its own candidate.
  const auto offer = [&](int source, int target, double slope)
  {
    const int current =
        neighborFlow[source] == -1 ? source : neighborFlow[source];
    if (steepest[source] < slope ||
        (steepest[source] == slope && current < target))
    {
      steepest[source] = static_cast<T>(slope);
      neighborFlow[source] = target;
    }
  };

  // compute steepest ascending neighbors
  for (int i = 0; i < Size(); i++)
  {
    for (const int j : neighbors[i])
    {
      const double slope = (y[j] - y[i]) / distances[sortedPair(i, j)];
      offer(i, j, slope);
      offer(j, i, -slope);
    }
  }

  // compute for each point its maximum based on steepest ascent
  flow.assign(Size(), -1);

  // RangeY() scans every point, so compute it once rather than per maximum
  const T rangeY = Size() > 0 ? RangeY() : 0;

  std::list<int> path;
  for (int i = 0; i < Size(); i++)
  {
    // If we have not identified this point's maximum, then we will do so
    //  now
    if (flow[i] == -1)
    {
      // Trace the upward flow from this point along path, until we reach a
      //  point that has no upward flow
      path.clear();
      int prev = i;
      while (prev != -1 && flow[prev] == -1)
      {
        path.push_back(prev);
        prev = ascending(prev);
      }
      int ext = -1;
      if (prev == -1)
      {
        ext = path.back();
        maxHierarchy[ext] = Merge<T>(rangeY, ext, ext);
      }
      else
      {
        ext = flow[prev];
      }

      for (const int index : path)
      {
        flow[index] = ext;
      }
    }
  }
}

template <typename T>
bool MorseComplex<T>::Above(int a, int b) const
{
  return y[a] > y[b] || (y[a] == y[b] && a > b);
}

template <typename T>
std::vector<typename MorseComplex<T>::death> MorseComplex<T>::SweepMaxima()
{
  const int count = Size();
  const auto above = [this](int a, int b) { return Above(a, b); };

  std::vector<int> order(count);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), above);

  // The sweep visits points out of index order, where looking each one up in
  //  the neighbor map costs more than copying the map once
  std::vector<std::vector<int>> adjacency(count);
  for (const auto &[point, adjacent] : neighbors)
  {
    adjacency[point].assign(adjacent.begin(), adjacent.end());
  }

  // Track the components of the superlevel sets with a union-find rooted at
  //  each component's maximum
  Forest components(count);
  std::vector<bool> swept(count, false);
  std::vector<death> deaths;
  std::vector<int> tops;
  for (const int point : order)
  {
    swept[point] = true;

    // The maxima of the components point joins: its higher neighbors'
    tops.clear();
    for (const int neighbor : adjacency[point])
    {
      if (swept[neighbor])
      {
        tops.push_back(components.Find(neighbor));
      }
    }
    // A point without a higher neighbor is a maximum, starting a component
    if (tops.empty())
    {
      continue;
    }
    std::sort(tops.begin(), tops.end());
    tops.erase(std::unique(tops.begin(), tops.end()), tops.end());

    // All but the highest of them die here
    const int oldest = *std::min_element(tops.begin(), tops.end(), above);
    for (const int top : tops)
    {
      if (top != oldest)
      {
        deaths.emplace_back(y[top] - y[point], point, top);
        components.Attach(top, oldest);
      }
    }
    components.Attach(point, oldest);
  }
  return deaths;
}

template <typename T>
void MorseComplex<T>::ComputeMaximaPersistence()
{
  // The sweep merges in order of saddle height, but each maximum records the
  //  one it merges into when the merges are ordered by persistence: replay
  //  them in that order. Equal persistences keep the sweep's order, so a
  //  maximum never merges into one that dies at a higher saddle.
  std::vector<death> deaths = SweepMaxima();
  std::stable_sort(deaths.begin(), deaths.end(),
                   [](const death &left, const death &right)
                   { return std::get<0>(left) < std::get<0>(right); });

  Forest merged(Size());
  for (const auto &[persistence, saddle, dying] : deaths)
  {
    // A maximum merges into whatever the region its saddle flows to has
    //  merged into by then, or, if that is itself, into whatever the
    //  smallest-indexed of the other regions above its saddle has
    int parent = merged.Find(flow[saddle]);
    if (parent == dying)
    {
      int region = -1;
      for (const int neighbor : neighbors[saddle])
      {
        if (Above(neighbor, saddle) && merged.Find(flow[neighbor]) != dying &&
            (region == -1 || flow[neighbor] < region))
        {
          region = flow[neighbor];
        }
      }
      parent = merged.Find(region);
    }
    merged.Attach(dying, parent);
    maxHierarchy[dying] = Merge<T>(persistence, saddle, parent);
  }
}

template <typename T>
MorseComplex<T>::MorseComplex(std::vector<T> &Xin, std::vector<T> &yin,
                              std::map<int, std::set<int>> &neighborhoods)
    : y(yin)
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

  neighbors = neighborhoods;

  computeDistances();
  SteepestEdge();
  ComputeMaximaPersistence();
}

template <typename T>
void MorseComplex<T>::computeDistances()
{
  distances.clear();

  const int dims = Dimension();
  for (const auto &neighborhood : neighbors)
  {
    const int i = neighborhood.first;
    for (const int j : neighborhood.second)
    {
      T dist = 0;
      for (int d = 0; d < dims; d++)
      {
        dist += ((X[d][i] - X[d][j]) * (X[d][i] - X[d][j]));
      }

      distances[sortedPair(i, j)] = sqrt(dist);
    }
  }
}

// Look-up Operations

template <typename T>
int MorseComplex<T>::Dimension()
{
  return static_cast<int>(X.size());
}

template <typename T>
int MorseComplex<T>::Size()
{
  return y.size();
}

// Computed Quantities

template <typename T>
T MorseComplex<T>::MinY()
{
  T minY = y[0];
  for (int i = 1; i < Size(); i++)
  {
    minY = minY > y[i] ? y[i] : minY;
  }
  return minY;
}

template <typename T>
T MorseComplex<T>::MaxY()
{
  T maxY = y[0];
  for (int i = 1; i < Size(); i++)
  {
    maxY = maxY < y[i] ? y[i] : maxY;
  }
  return maxY;
}

template <typename T>
T MorseComplex<T>::RangeY()
{
  return MaxY() - MinY();
}

template <typename T>
std::string MorseComplex<T>::to_json()
{
  std::stringstream stream;
  // Enough digits that each persistence reads back as the same value
  stream << std::setprecision(std::numeric_limits<T>::max_digits10);

  stream << "{\"Hierarchy\":[";
  for (auto entry = maxHierarchy.begin(); entry != maxHierarchy.end(); entry++)
  {
    if (entry != maxHierarchy.begin())
    {
      stream << ",";
    }
    stream << "{\"Persistence\":" << entry->second.persistence
           << ",\"Dying\":" << entry->first
           << ",\"Surviving\":" << entry->second.parent
           << ",\"Saddle\":" << entry->second.saddle << "}";
  }
  stream << "],\"Partitions\":[";
  for (auto i = flow.begin(); i != flow.end(); i++)
  {
    if (i != flow.begin())
    {
      stream << ",";
    }
    stream << *i;
  }
  stream << "]}";
  return stream.str();
}

template class MorseComplex<double>;
