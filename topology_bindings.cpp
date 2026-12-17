#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "MergeTree.h"
#include "MorseComplex.h"

namespace nb = nanobind;
using namespace nb::literals;

typedef MorseComplex<float> MorseComplexFloat;
typedef MergeTree<float> MergeTreeFloat;

// nanobind converts other dtypes and non-contiguous arrays to these on the way
// in, so Python can pass whatever NumPy arrays it has.
typedef nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>
    Matrix;
typedef nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>
    Vector;
typedef nb::ndarray<const int64_t, nb::shape<-1, 2>, nb::c_contig,
                    nb::device::cpu>
    EdgeArray;

// Stub types for the array arguments below
#define NUMERIC_ARRAY "numpy.typing.NDArray[numpy.number]"
#define INDEX_ARRAY "numpy.typing.NDArray[numpy.integer]"

static std::vector<float> to_vector(const float *data, size_t size)
{
  return std::vector<float>(data, data + size);
}

static void check_rows(const char *name, size_t rows, size_t expected)
{
  if (rows != expected)
  {
    throw nb::value_error((std::string(name) + " must have one entry per row "
                                               "of X")
                              .c_str());
  }
}

// Expands the (E, 2) array of undirected edges into the neighborhood map the
// C++ classes take, listing each edge under both of its endpoints.
static std::map<int, std::set<int>> to_neighborhoods(const EdgeArray &edges,
                                                     size_t count)
{
  std::map<int, std::set<int>> neighborhoods;
  for (size_t e = 0; e < edges.shape(0); e++)
  {
    int64_t a = edges(e, 0);
    int64_t b = edges(e, 1);
    if (a < 0 || b < 0 || (size_t)a >= count || (size_t)b >= count)
    {
      throw nb::index_error("edges must index rows of X");
    }
    neighborhoods[(int)a].insert((int)b);
    neighborhoods[(int)b].insert((int)a);
  }
  return neighborhoods;
}

// Only the float instantiations and the methods the Python layer calls are
// bound; everything else stays internal to the C++ code.
NB_MODULE(_topology, m)
{
  nb::class_<MorseComplexFloat>(m, "MorseComplexFloat")
      .def(
          "__init__",
          [](MorseComplexFloat *self, Matrix X, Vector Y,
             std::string gradientMethod, std::string persistenceType, Vector w,
             EdgeArray edges, bool verbosity)
          {
            size_t count = X.shape(0);
            check_rows("Y", Y.shape(0), count);
            check_rows("w", w.shape(0), count);
            std::vector<float> Xv = to_vector(X.data(), X.size());
            std::vector<float> Yv = to_vector(Y.data(), Y.size());
            std::vector<float> wv = to_vector(w.data(), w.size());
            std::map<int, std::set<int>> neighborhoods =
                to_neighborhoods(edges, count);
            // Build into a local without the GIL; everything it reads is a
            // C++ copy made above, so no Python object is touched meanwhile
            std::optional<MorseComplexFloat> result;
            {
              nb::gil_scoped_release release;
              result.emplace(Xv, Yv, gradientMethod, persistenceType, wv,
                             neighborhoods, verbosity);
            }
            new (self) MorseComplexFloat(std::move(*result));
          },
          // The generated stub would demand float32/int64 arrays, but any
          // numeric NumPy array is converted on the way in
          nb::sig(
              "def __init__(self, X: " NUMERIC_ARRAY ", Y: " NUMERIC_ARRAY
              ", gradientMethod: str, persistenceType: str, w: " NUMERIC_ARRAY
              ", edges: " INDEX_ARRAY ", verbosity: bool = False) -> None"),
          "X"_a, "Y"_a, "gradientMethod"_a, "persistenceType"_a, "w"_a,
          "edges"_a, "verbosity"_a = false)
      .def("to_json", &MorseComplexFloat::to_json);

  nb::class_<MergeTreeFloat>(m, "MergeTreeFloat")
      .def(
          "__init__",
          [](MergeTreeFloat *self, Matrix X, Vector Y,
             std::string gradientMethod, EdgeArray edges, bool verbosity)
          {
            size_t count = X.shape(0);
            check_rows("Y", Y.shape(0), count);
            std::vector<float> Xv = to_vector(X.data(), X.size());
            std::vector<float> Yv = to_vector(Y.data(), Y.size());
            std::map<int, std::set<int>> neighborhoods =
                to_neighborhoods(edges, count);
            std::optional<MergeTreeFloat> result;
            {
              nb::gil_scoped_release release;
              result.emplace(Xv, Yv, gradientMethod, neighborhoods, verbosity);
            }
            new (self) MergeTreeFloat(std::move(*result));
          },
          nb::sig("def __init__(self, X: " NUMERIC_ARRAY ", Y: " NUMERIC_ARRAY
                  ", gradientMethod: str, edges: " INDEX_ARRAY
                  ", verbosity: bool = False) -> None"),
          "X"_a, "Y"_a, "gradientMethod"_a, "edges"_a, "verbosity"_a = false)
      .def("Nodes", &MergeTreeFloat::Nodes)
      .def("Root", &MergeTreeFloat::Root)
      .def("Edges", &MergeTreeFloat::Edges)
      .def("AugmentedEdges", &MergeTreeFloat::AugmentedEdges);
}
