#ifndef PHARE_CORE_INNER_BOUNDARY_INNER_BC_CONTEXT_HPP
#define PHARE_CORE_INNER_BOUNDARY_INNER_BC_CONTEXT_HPP

namespace PHARE::core
{

template<typename PhysicalStateT>
struct InnerBCB0
{
    using type = void;
};

template<typename PhysicalStateT>
    requires requires { typename PhysicalStateT::vecfield_type; }
struct InnerBCB0<PhysicalStateT>
{
    using type = PhysicalStateT::vecfield_type;
};

template<typename PhysicalStateT>
struct InnerBCContext
{
    PhysicalStateT& statenew;
    PhysicalStateT const& state;
    double time{0.};
    double dt{0.};
    InnerBCB0<PhysicalStateT>::type const* B0{nullptr};
};

} // namespace PHARE::core

#endif
