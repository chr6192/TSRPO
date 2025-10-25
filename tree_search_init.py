"""
Tree Search Initialization Script

This script is imported by Ray workers to ensure tree_search config patching
is applied before any verl code runs.

Place this in the project root and add to Ray runtime_env:
    runtime_env:
      py_modules: [tree_search_init]
"""

# Import tree_search to apply config patching
import tree_search  # noqa: F401

print("✓ Tree search config patching applied in Ray worker")

