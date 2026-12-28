// The python module of a simulator, with refinement boxes that change at given steps: for the tests
// of moving levels, where tagging would choose the boxes itself. Everything else is the code of
// cpp_simulator.cpp. Used by tests/simulator/utilities/scheduled_boxes.py.

#include "phare_mpi.hpp"

#include "amr/wrappers/integrator.hpp"

#include <SAMRAI/tbox/DatabaseBox.h>
#include <SAMRAI/tbox/Dimension.h>
#include <SAMRAI/tbox/MemoryDatabase.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace PHARE::test
{
static constexpr std::size_t dimension = SCHEDULED_BOXES_DIMENSION;

// lower and upper cells, both included
using RefinedBox = std::array<std::vector<int>, 2>;
// [step][level the boxes are drawn on]
using Schedule = std::map<int, std::map<int, std::vector<RefinedBox>>>;

static Schedule schedule;
} // namespace PHARE::test


namespace PHARE::amr
{
// SAMRAI takes the boxes of the last step reached. It rebuilds all the refined levels when it goes
// from one step of the schedule to the next, even if the boxes are the same
template<>
std::shared_ptr<SAMRAI::tbox::MemoryDatabase>
getUserRefinementBoxesDatabase<test::dimension>(initializer::PHAREDict const& /*amr*/)
{
    auto const all = std::make_shared<SAMRAI::tbox::MemoryDatabase>("StandardTagAndInitialize");
    int i          = 0;
    for (auto const& [step, levels] : test::schedule)
    {
        auto const at = all->putDatabase("at_" + std::to_string(i++));
        at->putInteger("cycle", step);
        auto const tag = at->putDatabase("tag_0");
        tag->putString("tagging_method", "REFINE_BOXES");
        for (auto const& [level, boxes] : levels)
        {
            std::vector<SAMRAI::tbox::DatabaseBox> databaseBoxes;
            for (auto const& [lower, upper] : boxes)
                databaseBoxes.emplace_back(SAMRAI::tbox::Dimension{test::dimension}, lower.data(),
                                           upper.data());
            tag->putDatabase("level_" + std::to_string(level))
                ->putDatabaseBoxVector("boxes", databaseBoxes);
        }
        if (levels.empty()) // SAMRAI wants a level: one that never exists
        {
            std::array<int, test::dimension> zero{};
            tag->putDatabase("level_99")
                ->putDatabaseBoxVector(
                    "boxes", {SAMRAI::tbox::DatabaseBox{SAMRAI::tbox::Dimension{test::dimension},
                                                        zero.data(), zero.data()}});
        }
    }
    return all;
}
} // namespace PHARE::amr


#include "python3/cpp_simulator.hpp"

#include <pybind11/stl.h>

namespace PHARE::pydata
{
PYBIND11_MODULE(PHARE_CPP_MOD_NAME, m)
{
    declare_macro_sim(m);
    m.def("set_schedule", [](test::Schedule const& schedule) { test::schedule = schedule; });
}
} // namespace PHARE::pydata
