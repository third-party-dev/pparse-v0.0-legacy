#!/usr/bin/env bash

flatc -o . --binary --schema schema.fbs
flatc -o . --strict-json --json ../reflection.fbs -- ./schema.bfbs


flatc -o . --binary --schema rv1106.fbs
flatc -o . --strict-json --json ../reflection.fbs -- ./rv1106.bfbs
