add_library(pyc6_runtime STATIC
  model_input.cpp
  sim_executor.cpp
  system_runner.cpp
)
add_library(pycircuit::pyc6_runtime ALIAS pyc6_runtime)
find_package(Threads REQUIRED)
target_link_libraries(pyc6_runtime PUBLIC Threads::Threads)
target_include_directories(pyc6_runtime PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_compile_features(pyc6_runtime PUBLIC cxx_std_20)
set_target_properties(pyc6_runtime PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
install(TARGETS pyc6_runtime EXPORT pycircuitRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES
  "${PROJECT_SOURCE_DIR}/include/gfsim/model_api.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/model_input.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/dff.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/sampled_clock.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/fifo.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/SimObj.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/SimModule.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/WorkExecutor.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/SimSystem.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/ObservationSlot.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/SimExecutor.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/SystemRunner.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/bits.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/four_state.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/wire.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/collection.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/memory_detail.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/sync_mem.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/byte_mem.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/README.md"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gfsim")
install(FILES
  "${PROJECT_SOURCE_DIR}/include/verilog/dff.v"
  "${PROJECT_SOURCE_DIR}/include/verilog/dffe.v"
  "${PROJECT_SOURCE_DIR}/include/verilog/fifo.v"
  "${PROJECT_SOURCE_DIR}/include/verilog/sync_mem.v"
  "${PROJECT_SOURCE_DIR}/include/verilog/sync_mem_dp.v"
  "${PROJECT_SOURCE_DIR}/include/verilog/byte_mem.v"
  "${PROJECT_SOURCE_DIR}/include/verilog/README.md"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/verilog")
install(FILES
  "${PROJECT_SOURCE_DIR}/include/CODING_STYLE.md"
  "${PROJECT_SOURCE_DIR}/include/MODULE_TEMPLATE.md"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

# Queue-flow runtime consumed by the high-level `flow` target. It keeps the
# upstream GFSIM API under gfsim::flow and shares no symbols with pyc6_runtime.
add_library(pyc_flow_runtime STATIC
  flow/Logger.cpp
  flow/Reporter.cpp
  flow/SimAssert.cpp
  flow/SimGraph.cpp
  flow/SimMemory.cpp
  flow/SimSystem.cpp
  flow/SimTestbench.cpp
  flow/SimTrace.cpp
)
add_library(pycircuit::pyc_flow_runtime ALIAS pyc_flow_runtime)
target_include_directories(pyc_flow_runtime PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_compile_features(pyc_flow_runtime PUBLIC cxx_std_20)
set_target_properties(pyc_flow_runtime PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
install(TARGETS pyc_flow_runtime EXPORT pycircuitRuntimeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/Logger.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/RID.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/Reporter.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimAssert.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimMemory.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimModule.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimQueue.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimSystem.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimTestbench.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/SimTrace.h"
  "${PROJECT_SOURCE_DIR}/include/gfsim/flow/README.md"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gfsim/flow")
