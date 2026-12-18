#include "MorseComplex.h"
#include "UnionFind.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <sstream>
#include <time.h>
#include <utility>

int followChain(int i, std::map<int, int> &merge)
{
  while (merge[i] != i)
  {
    i = merge[i];
  }
  return i;
}

template <typename T>
int MorseComplex<T>::ascending(int index)
{
  return neighborFlow[index];
}

template <typename T>
void MorseComplex<T>::SteepestEdge()
{
  for (int i = 0; i < Size(); i++)
  {
    neighborFlow.push_back(-1);
  }

  // Store the gradient magnitude of each point's largest ascent/descent
  //  so we can verify if the next neighbor represents a larger jump.
  std::vector<T> G = std::vector<T>(Size(), 0);

  // compute steepest ascending neighbors
  for (int i = 0; i < (int)Size(); i++)
  {
    std::set<int> Ni = neighbors[i];
    int j; // An index adjacent to i

    for (std::set<int>::iterator it = Ni.begin(); it != Ni.end(); it++)
    {
      j = *it;

      double g = (y[j] - y[i]) / distances[sortedPair(i, j)];
      // Compare to i's neighborhood
      if (G[i] < g)
      {
        // j is a steeper ascent than current
        G[i] = g;
        neighborFlow[i] = j;
      }
      else if (G[i] == g && neighborFlow[i] != -1 && neighborFlow[i] < j)
      {
        // j is as steep an ascent as current,
        //  and j is a larger index than current
        G[i] = g;
        neighborFlow[i] = j;
      }
      else if (G[i] == g && neighborFlow[i] == -1 && i < j)
      {
        // j is as steep an ascent as current,
        //  and current is not set and j is larger than i
        G[i] = g;
        neighborFlow[i] = j;
      }

      // Look to j's neighborhood
      if (G[j] < -g)
      {
        // i is a steeper ascent than current
        G[j] = -g;
        neighborFlow[j] = i;
      }
      else if (G[j] == -g && neighborFlow[j] != -1 && neighborFlow[j] < i)
      {
        // i is as steep an ascent as current,
        //  and i is a larger index than current
        G[j] = -g;
        neighborFlow[j] = i;
      }
      else if (G[j] == -g && neighborFlow[j] == -1 && j < i)
      {
        // i is as steep an ascent as current,
        //  and current is not set and i is larger than j
        G[j] = -g;
        neighborFlow[j] = i;
      }
    }
  }

  // compute for each point its maximum based on steepest ascent
  for (int i = 0; i < Size(); i++)
  {
    flow.push_back(-1);
  }

  // RangeY() scans every point, so compute it once rather than per maximum
  T rangeY = Size() > 0 ? RangeY() : 0;

  std::list<int> path;
  for (int i = 0; i < Size(); i++)
  {
    // If we have not identified this point's maximum, then we will do so
    //  now
    if (flow[i] == -1)
    {
      // Recursively trace the upward flow from this point along path,
      //  until we reach a point that has no upward flow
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

      for (std::list<int>::iterator it = path.begin(); it != path.end(); ++it)
      {
        flow[*it] = ext;
      }
    }
  }
}

template <typename T>
void MorseComplex<T>::ComputeMaximaPersistence()
{
  // initial persistences
  // store as pairs of extrema such that p.first merges to p.second (e.g.
  // p.second is the max with the larger function value
  map_pi_pfi pinv;
  for (int i = 0; i < Size(); i++)
  {
    int e1 = flow[i];
    int saddleIdx;

    std::set<int> Ni = neighbors[i];
    int j; // An index adjacent to i

    for (std::set<int>::iterator it = Ni.begin(); it != Ni.end(); it++)
    {
      j = *it;

      int e2 = flow[j];
      if (e1 != e2)
      {
        // p should have the merging index in the first position and the parent
        //  in the second
        int_pair p(e1, e2);
        if (y[e1] > y[e2] || (y[e1] == y[e2] && e1 > e2))
        {
          p.first = e2;
          p.second = e1;
        }

        saddleIdx = y[i] < y[j] ? i : j;

        T pers = y[p.first] - y[saddleIdx];

        map_pi_pfi_it it = pinv.find(p);
        if (it != pinv.end())
        {
          T tmpPers = (*it).second.first;
          int tmpSaddle = (*it).second.second;
          if (pers < tmpPers || (pers == tmpPers && tmpSaddle < saddleIdx))
          {
            (*it).second = std::pair<T, int>(pers, saddleIdx);
            maxHierarchy[p.first].parent = p.second;
            maxHierarchy[p.first].saddle = saddleIdx;
          }
        }
        else
        {
          pinv[p] = std::pair<T, int>(pers, saddleIdx);
          maxHierarchy[p.first].parent = p.second;
          maxHierarchy[p.first].saddle = saddleIdx;
        }
      }
    }
  }

  merge_queue persistence;
  for (map_pi_pfi_it it = pinv.begin(); it != pinv.end(); ++it)
  {
    persistence.insert(merge_candidate((*it).second, (*it).first));
  }

  // compute final persistences - recursively merge smallest persistence
  // extrema and update remaining peristencies depending on the merge

  // First, set each maximum to merge into itself
  std::map<int, int> merge;
  for (persistence_map_it it = maxHierarchy.begin(); it != maxHierarchy.end();
       it++)
  {
    merge[it->first] = it->first;
  }

  map_pi_pfi pinv2;
  while (!persistence.empty())
  {
    typename merge_queue::iterator it = persistence.begin();
    int_pair p = (*it).second;

    // store old extrema merging pair and persistence
    int_pair pold = p;
    double pers = (*it).first.first;
    int saddleIdx = (*it).first.second;

    // find new marging pair, based on possible previous merges
    // make sure that p.first is the less significant extrema as before
    p.first = followChain(p.first, merge);
    p.second = followChain(p.second, merge);

    if (y[p.first] > y[p.second])
    {
      std::swap(p.second, p.first);
    }

    // remove current merge pair from list
    persistence.erase(it);

    // are the extrema already merged?
    if (p.first == p.second)
    {
      continue;
    }

    // check if there is new merge pair with increased persistence (or same
    //  persistence and a larger index maximum)
    T diff = y[p.first] - y[pold.first];
    if (diff > 0 || (diff == 0 && p.first > pold.first))
    {
      // if the persistence increased insert into the persistence list and
      // merge possible other extrema with smaller persistence values first
      double npers = pers + diff;
      persistence.insert(
          merge_candidate(std::pair<T, int>(npers, saddleIdx), p));
    }
    // otherwise merge the pair
    else
    {
      // check if the pair has not been previously merged
      map_pi_pfi_it invIt = pinv2.find(p);
      if (pinv2.end() == invIt)
      {
        merge[p.first] = p.second;
        maxHierarchy[p.first].persistence = pers;
        maxHierarchy[p.first].parent = p.second;
        maxHierarchy[p.first].saddle = saddleIdx;

        pinv2[p] = std::pair<T, int>(pers, saddleIdx);
      }
    }
  }
}

template <typename T>
MorseComplex<T>::MorseComplex(std::vector<T> &Xin, std::vector<T> &yin,
                              std::map<int, std::set<int>> &neighborhoods)
{
  int M = Xin.size() / yin.size();
  int N = yin.size();

  X = std::vector<std::vector<T>>(M, std::vector<T>(N, 0));
  y = yin;

  for (int n = 0; n < N; n++)
  {
    for (int m = 0; m < M; m++)
    {
      X[m][n] = Xin[n * M + m];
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

  int i, j;
  std::set<int> Ni;
  int dims = Dimension();

  for (std::map<int, std::set<int>>::iterator it = neighbors.begin();
       it != neighbors.end(); it++)
  {
    i = it->first;
    Ni = it->second;

    for (std::set<int>::iterator it = Ni.begin(); it != Ni.end(); it++)
    {
      j = *it;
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
  return (int)X.size();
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
  persistence_map_it it;
  std::stringstream stream;

  stream << "{\"Hierarchy\":[";
  for (it = maxHierarchy.begin(); it != maxHierarchy.end(); it++)
  {
    if (it != maxHierarchy.begin())
    {
      stream << ",";
    }
    stream << "{\"Persistence\":" << it->second.persistence
           << ",\"Dying\":" << it->first
           << ",\"Surviving\":" << it->second.parent
           << ",\"Saddle\":" << it->second.saddle << "}";
  }
  stream << "],\"Partitions\":[";
  for (std::vector<int>::iterator i = flow.begin(); i != flow.end(); i++)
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
template class MorseComplex<float>;
