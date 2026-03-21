CC      ?= gcc
CFLAGS  ?= -O2 -Wall -I.
TARGET  := flash_attn_host

all: $(TARGET)

$(TARGET): flash_attn_host.c flash_attn_api.h
	$(CC) $(CFLAGS) -o $@ $< -lrt

clean:
	rm -f $(TARGET)

.PHONY: all clean
