cmake_minimum_required (VERSION 3.20.1)

project(test-scheduled-boxes)

# for the fully kinetic simulators that are built (src/python3, configured after the tests)
if(PHARE_PERMUTATIONS)
  file(STRINGS ${PHARE_PERMUTATIONS} BUILT)
else()
  file(STRINGS "${PHARE_PROJECT_DIR}/res/sim/all.txt" BUILT)
endif()

foreach(PERMUTATION "1,1,2" "2,1,4")
  if(NOT "${PERMUTATION},FK" IN_LIST BUILT)
    continue()
  endif()
  string(REPLACE "," "_" ID ${PERMUTATION})

  set(MOD_STR scheduled_boxes_${ID}_FK)
  string(SUBSTRING ${PERMUTATION} 0 1 DIMENSION)
  pybind11_add_module(${MOD_STR} scheduled_boxes.cpp)
  target_link_libraries(${MOD_STR} PUBLIC phare_simulator)
  target_compile_options(${MOD_STR} PRIVATE
      ${PHARE_WERROR_FLAGS}
      -DPHARE_HAS_HIGHFIVE=${PHARE_HAS_HIGHFIVE}
      -DSCHEDULED_BOXES_DIMENSION=${DIMENSION}
      -DPHARE_CPP_MOD_NAME=${MOD_STR}
      -DPHARE_SIM_ID=${ID}_FK
      "-DPHARE_SIM_STR=${PERMUTATION},ReconstructionType::MHDOff,SlopeLimiterType::MHDOff,RiemannSolverType::MHDOff,true"
  )
  set_target_properties(${MOD_STR} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/pybindlibs"
      INTERPROCEDURAL_OPTIMIZATION ${PHARE_INTERPROCEDURAL_OPTIMIZATION})
  set_property(TARGET ${MOD_STR} APPEND_STRING PROPERTY LINK_FLAGS " ${PHARE_LINK_FLAGS}")
endforeach()
