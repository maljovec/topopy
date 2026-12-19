#ifndef MC_H
#define MC_H

#include <iostream>
#include <list>
#include <map>
#include <set>
#include <sstream>
#include <vector>

/**
 * Merge data structure
 * A integer index to describe the parent and saddle point samples, and
 * a floating point value to describe the persistence of a particular
 * point sample labeled as either a local minimum or a local maximum
 */
template <typename T>
struct Merge
{
  Merge() : persistence(-1), saddle(-1), parent(-1) {}

  Merge(T pers, int saddleIdx, int parentIdx)
      : persistence(pers), saddle(saddleIdx), parent(parentIdx)
  {
  }

  T persistence;
  int saddle;
  int parent;
};

/**
 * Approximate Morse Complex.
 * Stores the hierarchical decomposition of an arbitrary point cloud
 * according to its estimated gradient flow.
 */
template <typename T>
class MorseComplex
{
public:
  /* Here are a list of typedefs to make things more compact and
   * readable
   */
  using int_pair = std::pair<int, int>;

  using map_pi_pfi = typename std::map<int_pair, std::pair<T, int>>;
  using map_pi_pfi_it = typename map_pi_pfi::iterator;

  // Merge candidates ordered by (persistence, saddle), then by the pair
  // itself. The pair is part of the key so that pairs sharing a persistence
  // and saddle are all kept, rather than overwriting one another.
  using merge_candidate = typename std::pair<std::pair<T, int>, int_pair>;
  using merge_queue = typename std::set<merge_candidate>;

  using persistence_map = typename std::map<int, Merge<T>>;
  using persistence_map_it = typename std::map<int, Merge<T>>::iterator;

  /**
   * Constructor that will decompose a passed in dataset, note the user
   * passes in a list of candidate edges from which it will prune
   * accordingly using ngl
   * @param Xin flattened vector of input data in row-major order
   * @param yin vector of response values in a one-to-one correspondence
   *        with Xin
   * @param neighborhoods a map where the keys are individual indices
   *        and the values are sets of indices that are connected to
   *        that key index
   *        (TODO consider using a vector< set<int> > here)
   */
  MorseComplex(std::vector<T> &Xin, std::vector<T> &yin,
               std::map<int, std::set<int>> &neighborhoods);

  /**
   * Returns the number of input dimensions in the associated dataset
   */
  int Dimension();

  /**
   * Returns the number of sample points in the associated dataset
   */
  int Size();

  /**
   * Returns the global maximum value attained by the output of the
   * associated dataset
   */
  T MaxY();

  /**
   * Returns the global minimum value attained by the output of the
   * associated dataset
   */
  T MinY();

  /**
   * Returns MaxY()-MinY()
   */
  T RangeY();

  /**
   * Returns a formatted string that can be used to determine the merge
   * hierarchy of the topological decomposition of the associated
   * dataset
   */
  std::string to_json();

private:
  /** Input data matrix */
  std::vector<std::vector<T>> X;
  /** Output data vector */
  std::vector<T> y;

  /** Maps a list of points that are neighbors of the index */
  std::map<int, std::set<int>> neighbors;

  /**
   * Maps an index pair (smaller vakye first) to the distance between
   * the two points represented by these indices
   */
  std::map<int_pair, T> distances;

  /**
   * Estimated neighbor gradient flow
   */
  std::vector<int> neighborFlow;

  /**
   * Local minimum/maximum index to which each point flows to
   */
  std::vector<int> flow;

  /**
   * The simplification hierarchy for all of the maxima
   * The key is the maximum index and the value is the persistence
   * value, extrema index into which this merges, and the cancelling
   * saddle
   */
  persistence_map maxHierarchy;

  /**
   * Returns the ascending neighbor of the sample specified by index
   * @param index integer specifying the unique sample to query
   */
  int ascending(int index);

  /**
   * Compute and locally store the distances associated to each edge in
   * the graph. This will be used to estimate gradient magnitudes.
   */
  void computeDistances();

  /**
   * Estimates each point's integral line by steepest ascent
   */
  void SteepestEdge();

  //////////////////////////////////////////////////////////////////////
  // Persistence Simplification

  /**
   * Records pair as a merge candidate through saddleIdx, unless pairs already
   * holds it with a lower persistence (or the same persistence and a larger
   * saddle index)
   */
  void OfferMergePair(map_pi_pfi &pairs, int_pair pair, T pers, int saddleIdx);

  /**
   * Returns each pair of neighboring maxima with the saddle and persistence
   * at which they first meet
   */
  map_pi_pfi InitialMergePairs();

  /**
   * Creates the full merge hierarchy
   */
  void ComputeMaximaPersistence();
};

#endif // MC_H
