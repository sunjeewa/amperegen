# Embeds a file as a null-terminated C++ char byte-array header.
# Avoids MSVC C2026 (16,380-byte single string literal limit) and delimiter collisions.
# Usage: cmake -DINPUT=<file> -DOUTPUT=<header> -DSYMBOL=<name> -P embed_file.cmake
if(NOT INPUT OR NOT OUTPUT OR NOT SYMBOL)
  message(FATAL_ERROR "embed_file.cmake requires -DINPUT, -DOUTPUT and -DSYMBOL")
endif()

file(READ "${INPUT}" _hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "char(0x\\1)," _bytes "${_hex}")
# Wrap lines every 16 entries for readable diffs / fast parsing
string(REGEX REPLACE "((char\\(0x[0-9a-f][0-9a-f]\\),){16})" "  \\1\n" _wrapped "${_bytes}")

get_filename_component(_out_dir "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")

set(_tmp "${OUTPUT}.tmp")
file(WRITE "${_tmp}"
  "// Generated from ${INPUT} by cmake/embed_file.cmake. Do not edit.\n"
  "#pragma once\n\n"
  "namespace amperegen {\n\n"
  "inline constexpr char ${SYMBOL}[] = {\n"
  "${_wrapped}\n"
  "  '\\0'\n"
  "};\n\n"
  "}  // namespace amperegen\n")

# Only replace the output when the content changed, to avoid needless recompiles.
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_tmp}" "${OUTPUT}")
file(REMOVE "${_tmp}")
