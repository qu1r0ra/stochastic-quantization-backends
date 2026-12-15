#ifndef SQ_SHA256_H
#define SQ_SHA256_H

#include <stddef.h>
#include <stdint.h>

#define SQ_SHA256_HEX_SIZE 65

/* Compute the lowercase 64-character hex SHA-256 digest of data[0..length). */
void sq_sha256_hex(const uint8_t *data, size_t length,
                   char out_hex[SQ_SHA256_HEX_SIZE]);

#endif
