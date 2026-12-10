# Build the local machine-code routing extension (C11 shared library).
#
#   make          -> build yardnet/libyardcore.so
#   make clean    -> remove build artifacts
#
# The Python package loads yardnet/libyardcore.so through ctypes; no Python
# C-API dependency is required at build time.

CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -fPIC
LDFLAGS ?= -shared

CORE_SRC := native/yard_core.c
CORE_H   := native/yard_core.h
OUT_SO   := yardnet/libyardcore.so

.PHONY: all clean test

all: $(OUT_SO)

$(OUT_SO): $(CORE_SRC) $(CORE_H)
	@mkdir -p yardnet
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $(CORE_SRC)

# A static-ish syntax/object check used by CI before linking.
object: native/yard_core.o

native/yard_core.o: $(CORE_SRC) $(CORE_H)
	$(CC) $(CFLAGS) -c -o $@ $(CORE_SRC)

clean:
	rm -f $(OUT_SO) native/yard_core.o
