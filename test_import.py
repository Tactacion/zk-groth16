import sys
print(f"Python Path: {sys.path}")

try:
    import zk_monet
    print("Successfully imported zk_monet module")
except ImportError as e:
    print(f"Error importing zk_monet: {e}")