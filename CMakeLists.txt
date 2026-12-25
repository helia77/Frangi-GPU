#Specify the version being used aswell as the language
cmake_minimum_required(VERSION "3.24")

#GPU architectures to build for: all that this CUDA version supports, unless set by the user
#(for example -DCMAKE_CUDA_ARCHITECTURES=86, or native for the card in this machine)
if ( NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS} )
	set(CMAKE_CUDA_ARCHITECTURES all-major CACHE STRING "CUDA architectures")
endif()

#Name your project here
project("tirafrangi" LANGUAGES CXX CUDA)


#set the module directory
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}")
set(CMAKE_CXX_STANDARD 20)

#pip install builds only the Python module, which needs CUDA but not TIRA or the image libraries
if ( SKBUILD )
	find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
	find_package(pybind11 CONFIG REQUIRED)
	pybind11_add_module(_core NO_EXTRAS python/bindings.cpp frangi3.cpp frangi3.cu)
	install(TARGETS _core LIBRARY DESTINATION frangi_gpu)
	return()
endif()


find_package(TIRA REQUIRED)

#TIRA reads and writes images with CImg, which needs these
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
set(IMAGE_LIBS JPEG::JPEG PNG::PNG)
if ( UNIX )
	find_package(X11 REQUIRED)
	list(APPEND IMAGE_LIBS X11::X11)
endif()


#build the executable in the binary directory on MS Visual Studio
if ( MSVC )
	SET( CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG "${OUTPUT_DIRECTORY}")
	SET( CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${OUTPUT_DIRECTORY}")
	SET( LIBRARY_OUTPUT_DIRECTORY_DEBUG "${OUTPUT_DIRECTORY}")
	SET( LIBRARY_OUTPUT_DIRECTORY_RELEASE "${OUTPUT_DIRECTORY}")
	add_definitions(-D_CRT_SECURE_NO_WARNINGS)
	add_definitions(-D_SCL_SECURE_NO_WARNINGS)
endif ( MSVC )

configure_file(brain.bmp 
				brain.bmp COPYONLY)


#set the include directories
include_directories(
			${CMAKE_CURRENT_BINARY_DIR}
			${CMAKE_CURRENT_SOURCE_DIR}
			${TIRA_INCLUDE_DIRS}
)

#create an executable
add_executable(tirafrangi
				frangi.cpp
				gpu.cu
				frangi3.cpp
				frangi3.cu
)

target_link_libraries(tirafrangi
				${CMAKE_DL_LIBS}
				${IMAGE_LIBS}
)

#GPU vs CPU test, builds frangi.cpp without its main
add_executable(test_gpu_cpu
				test_gpu_cpu.cpp
				frangi.cpp
				gpu.cu
				frangi3.cpp
				frangi3.cu
)
target_compile_definitions(test_gpu_cpu PRIVATE FRANGI_NO_MAIN)

target_link_libraries(test_gpu_cpu
				${CMAKE_DL_LIBS}
				${IMAGE_LIBS}
)

enable_testing()
add_test(NAME gpu_vs_cpu COMMAND test_gpu_cpu WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
