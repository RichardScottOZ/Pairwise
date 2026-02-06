"""
Simple example demonstrating pairwise parallel processing without geospatial dependencies.

This example shows the core PairwiseProcessor in action with simple numeric data.
"""

from pairwise import PairwiseProcessor, ParallelConfig
import time


def square_numbers(batch):
    """Square all numbers in a batch."""
    return [x ** 2 for x in batch]


def merge_flat(results):
    """Merge list of lists into flat list."""
    return [item for sublist in results for item in sublist]


def main():
    print("Pairwise Parallel Processing - Simple Example")
    print("=" * 50)
    
    # Create test data
    data = list(range(1000))
    print(f"\nProcessing {len(data)} numbers...")
    
    # Example 1: Use all cores
    print("\n1. Processing with all cores...")
    processor = PairwiseProcessor()
    print(f"   Using {processor.config.num_processes} CPU cores")
    
    start = time.time()
    result = processor.process_features(
        features=data,
        operation=square_numbers,
        merge_function=merge_flat
    )
    elapsed = time.time() - start
    
    print(f"   Completed in {elapsed:.4f} seconds")
    print(f"   First 5 results: {result[:5]}")
    print(f"   Last 5 results: {result[-5:]}")
    
    # Example 2: Use 2 cores
    print("\n2. Processing with 2 cores...")
    config = ParallelConfig(factor=2)
    processor = PairwiseProcessor(config)
    
    start = time.time()
    result = processor.process_features(
        features=data,
        operation=square_numbers,
        merge_function=merge_flat
    )
    elapsed = time.time() - start
    
    print(f"   Completed in {elapsed:.4f} seconds")
    
    # Example 3: Single process
    print("\n3. Processing with single core...")
    config = ParallelConfig(factor=1)
    processor = PairwiseProcessor(config)
    
    start = time.time()
    result = processor.process_features(
        features=data,
        operation=square_numbers,
        merge_function=merge_flat
    )
    elapsed = time.time() - start
    
    print(f"   Completed in {elapsed:.4f} seconds")
    
    # Example 4: Custom batch size
    print("\n4. Processing with custom batch size...")
    processor = PairwiseProcessor(ParallelConfig(factor=4))
    
    result = processor.process_features(
        features=data[:100],  # Use smaller dataset
        operation=square_numbers,
        batch_size=10,  # Process 10 items per batch
        merge_function=merge_flat
    )
    
    print(f"   Processed {len(result)} numbers")
    print(f"   Verification: 10^2 = {result[10]}, expected 100")
    
    print("\n✓ All examples completed successfully!")
    print("\nThis demonstrates the core parallel processing engine.")
    print("For geospatial operations, install geopandas and see examples/basic_buffer.py")


if __name__ == "__main__":
    main()
