#include "MorseComplex.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
int followChain(int index, std::map<int, int> &merge)
{
  while (merge[index] != index)
  {
    index = merge[index];
  }
  return index;
}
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
void MorseComplex<T>::OfferMergePair(map_pi_pfi &pairs, int_pair pair, T pers,
                                     int saddleIdx)
{
  const auto known = pairs.find(pair);
  if (known != pairs.end())
  {
    const T knownPers = known->second.first;
    const int knownSaddle = known->second.second;
    if (!(pers < knownPers || (pers == knownPers && knownSaddle < saddleIdx)))
    {
      return;
    }
    known->second = std::pair<T, int>(pers, saddleIdx);
  }
  else
  {
    pairs[pair] = std::pair<T, int>(pers, saddleIdx);
  }
  maxHierarchy[pair.first].parent = pair.second;
  maxHierarchy[pair.first].saddle = saddleIdx;
}

template <typename T>
typename MorseComplex<T>::map_pi_pfi MorseComplex<T>::InitialMergePairs()
{
  // store as pairs of extrema such that p.first merges to p.second (e.g.
  // p.second is the max with the larger function value
  map_pi_pfi pinv;
  for (int i = 0; i < Size(); i++)
  {
    const int e1 = flow[i];
    for (const int j : neighbors[i])
    {
      const int e2 = flow[j];
      if (e1 == e2)
      {
        continue;
      }

      // p should have the merging index in the first position and the parent
      //  in the second
      int_pair p(e1, e2);
      if (y[e1] > y[e2] || (y[e1] == y[e2] && e1 > e2))
      {
        p.first = e2;
        p.second = e1;
      }

      const int saddleIdx = y[i] < y[j] ? i : j;
      OfferMergePair(pinv, p, y[p.first] - y[saddleIdx], saddleIdx);
    }
  }
  return pinv;
}

template <typename T>
void MorseComplex<T>::ComputeMaximaPersistence()
{
  merge_queue persistence;
  for (const auto &pair : InitialMergePairs())
  {
    persistence.insert(merge_candidate(pair.second, pair.first));
  }

  // compute final persistences - recursively merge smallest persistence
  // extrema and update remaining peristencies depending on the merge

  // First, set each maximum to merge into itself
  std::map<int, int> merge;
  for (const auto &maximum : maxHierarchy)
  {
    merge[maximum.first] = maximum.first;
  }

  map_pi_pfi pinv2;
  while (!persistence.empty())
  {
    const auto next = persistence.begin();
    int_pair p = next->second;

    // store old extrema merging pair and persistence
    const int_pair pold = p;
    const double pers = next->first.first;
    const int saddleIdx = next->first.second;

    // find new marging pair, based on possible previous merges
    // make sure that p.first is the less significant extrema as before
    p.first = followChain(p.first, merge);
    p.second = followChain(p.second, merge);

    if (y[p.first] > y[p.second])
    {
      std::swap(p.second, p.first);
    }

    // remove current merge pair from list
    persistence.erase(next);

    // are the extrema already merged?
    if (p.first == p.second)
    {
      continue;
    }

    // check if there is new merge pair with increased persistence (or same
    //  persistence and a larger index maximum)
    const T diff = y[p.first] - y[pold.first];
    if (diff > 0 || (diff == 0 && p.first > pold.first))
    {
      // if the persistence increased insert into the persistence list and
      // merge possible other extrema with smaller persistence values first
      const double npers = pers + diff;
      persistence.insert(
          merge_candidate(std::pair<T, int>(npers, saddleIdx), p));
    }
    // otherwise merge the pair, unless it has been merged before
    else if (pinv2.find(p) == pinv2.end())
    {
      merge[p.first] = p.second;
      maxHierarchy[p.first].persistence = pers;
      maxHierarchy[p.first].parent = p.second;
      maxHierarchy[p.first].saddle = saddleIdx;

      pinv2[p] = std::pair<T, int>(pers, saddleIdx);
    }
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
