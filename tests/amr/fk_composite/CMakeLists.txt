cmake_minimum_required (VERSION 3.20.1)

project(test-fk-composite)

add_executable(${PROJECT_NAME} test_main.cpp)

target_include_directories(${PROJECT_NAME} PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  ${GTEST_INCLUDE_DIRS}
  )

target_link_libraries(${PROJECT_NAME} PRIVATE
  phare_simulator
  ${GTEST_LIBS}
)

add_no_mpi_phare_test(${PROJECT_NAME} ${CMAKE_CURRENT_BINARY_DIR})

if(testMPI)
  add_mpi_phare_test(${PROJECT_NAME} 4 ${CMAKE_CURRENT_BINARY_DIR})
endif()
