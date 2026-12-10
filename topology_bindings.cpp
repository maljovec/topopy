#include <nanobind/nanobind.h>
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

// Only the float instantiations and the methods the Python layer calls are
// bound; everything else stays internal to the C++ code.
NB_MODULE(_topology, m)
{
  nb::class_<MorseComplexFloat>(m, "MorseComplexFloat")
      .def(nb::init<std::vector<float> &, std::vector<float> &, std::string,
                    std::string, std::vector<float> &,
                    std::map<int, std::set<int>> &, bool>(),
           "X"_a, "Y"_a, "gradientMethod"_a, "persistenceType"_a, "w"_a,
           "neighborhoods"_a, "verbosity"_a = false)
      .def("to_json", &MorseComplexFloat::to_json);

  nb::class_<MergeTreeFloat>(m, "MergeTreeFloat")
      .def(nb::init<std::vector<float> &, std::vector<float> &, std::string,
                    std::map<int, std::set<int>> &, bool>(),
           "X"_a, "Y"_a, "gradientMethod"_a, "neighborhoods"_a,
           "verbosity"_a = false)
      .def("Nodes", &MergeTreeFloat::Nodes)
      .def("Root", &MergeTreeFloat::Root)
      .def("Edges", &MergeTreeFloat::Edges)
      .def("AugmentedEdges", &MergeTreeFloat::AugmentedEdges);
}
