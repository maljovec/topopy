#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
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

// nanobind converts other dtypes and non-contiguous arrays to these on the way
// in, so Python can pass whatever NumPy arrays it has.
using Matrix =
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Vector =
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using EdgeArray =
    nb::ndarray<const int64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

namespace
{
// The generated stub would demand float64/int64 arrays, but any numeric NumPy
// array is converted on the way in, so both constructors declare these types
constexpr const char *init_signature =
    "def __init__(self, X: numpy.typing.NDArray[numpy.number], "
    "Y: numpy.typing.NDArray[numpy.number], "
    "edges: numpy.typing.NDArray[numpy.integer]) -> None";

std::vector<double> to_vector(const double *data, size_t size)
{
  return {data, data + size};
}

void check_rows(const char *name, size_t rows, size_t expected)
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
std::map<int, std::set<int>> to_neighborhoods(const EdgeArray &edges,
                                              size_t count)
{
  std::map<int, std::set<int>> neighborhoods;
  for (size_t e = 0; e < edges.shape(0); e++)
  {
    int64_t a = edges(e, 0);
    int64_t b = edges(e, 1);
    if (a < 0 || b < 0 || static_cast<size_t>(a) >= count ||
        static_cast<size_t>(b) >= count)
    {
      throw nb::index_error("edges must index rows of X");
    }
    neighborhoods[static_cast<int>(a)].insert(static_cast<int>(b));
    neighborhoods[static_cast<int>(b)].insert(static_cast<int>(a));
  }
  return neighborhoods;
}
} // namespace

// Only the double instantiations and the methods the Python layer calls are
// bound; everything else stays internal to the C++ code.
// NB_MODULE expands to nanobind's own definitions, which these checks flag,
// and m is its own by-value parameter
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,cppcoreguidelines-pro-type-cstyle-cast,misc-use-anonymous-namespace,bugprone-signed-bitwise,cppcoreguidelines-avoid-non-const-global-variables,performance-unnecessary-value-param)
NB_MODULE(_topology, m)
{
  nb::class_<MorseComplex<double>>(m, "MorseComplex")
      .def(
          "__init__",
          [](MorseComplex<double> *self, const Matrix &X, const Vector &Y,
             const EdgeArray &edges)
          {
            const size_t count = X.shape(0);
            check_rows("Y", Y.shape(0), count);
            std::vector<double> xValues = to_vector(X.data(), X.size());
            std::vector<double> yValues = to_vector(Y.data(), Y.size());
            std::map<int, std::set<int>> neighborhoods =
                to_neighborhoods(edges, count);
            // Build into a local without the GIL; everything it reads is a
            // C++ copy made above, so no Python object is touched meanwhile
            std::optional<MorseComplex<double>> result;
            {
              const nb::gil_scoped_release release;
              result.emplace(xValues, yValues, neighborhoods);
            }
            new (self) MorseComplex<double>(std::move(*result));
          },
          nb::sig(init_signature), "X"_a, "Y"_a, "edges"_a)
      .def("to_json", &MorseComplex<double>::to_json);

  nb::class_<MergeTree<double>>(m, "MergeTree")
      .def(
          "__init__",
          [](MergeTree<double> *self, const Matrix &X, const Vector &Y,
             const EdgeArray &edges)
          {
            const size_t count = X.shape(0);
            check_rows("Y", Y.shape(0), count);
            std::vector<double> xValues = to_vector(X.data(), X.size());
            std::vector<double> yValues = to_vector(Y.data(), Y.size());
            std::map<int, std::set<int>> neighborhoods =
                to_neighborhoods(edges, count);
            std::optional<MergeTree<double>> result;
            {
              const nb::gil_scoped_release release;
              result.emplace(xValues, yValues, neighborhoods);
            }
            new (self) MergeTree<double>(std::move(*result));
          },
          nb::sig(init_signature), "X"_a, "Y"_a, "edges"_a)
      .def("Nodes", &MergeTree<double>::Nodes)
      .def("Root", &MergeTree<double>::Root)
      .def("Edges", &MergeTree<double>::Edges)
      .def("AugmentedEdges", &MergeTree<double>::AugmentedEdges);
}
