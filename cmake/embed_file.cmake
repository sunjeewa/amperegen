# Embeds a file as a C++ raw string literal header.
# Usage: cmake -DINPUT=<file> -DOUTPUT=<header> -DSYMBOL=<name> -P embed_file.cmake
if(NOT INPUT OR NOT OUTPUT OR NOT SYMBOL)
  message(FATAL_ERROR "embed_file.cmake requires -DINPUT, -DOUTPUT and -DSYMBOL")
endif()
file(READ "${INPUT}" _content)
set(_delim "AMPEREGEN_EMBED")
string(FIND "${_content}" ")${_delim}\"" _pos)
if(NOT _pos EQUAL -1)
  message(FATAL_ERROR "${INPUT} contains the raw-string delimiter )${_delim}\"")
endif()
set(_tmp "${OUTPUT}.tmp")
file(WRITE "${_tmp}"
  "// Generated from ${INPUT} by cmake/embed_file.cmake. Do not edit.\n"
  "#pragma once\n\n"
  "namespace amperegen {\n\n"
  "inline constexpr char ${SYMBOL}[] = R\"${_delim}(\n"
  "${_content}"
  ")${_delim}\";\n\n"
  "}  // namespace amperegen\n")
# Only replace the output when the content changed, to avoid needless recompiles.
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_tmp}" "${OUTPUT}")
file(REMOVE "${_tmp}")
