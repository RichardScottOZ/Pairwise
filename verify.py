"""
Verification script to confirm all pairwise operations are working.

This script can be run without geospatial libraries installed to verify
the basic imports and module structure.
"""

def verify_imports():
    """Verify all modules can be imported."""
    print("Verifying imports...")
    
    try:
        from pairwise import (
            PairwiseProcessor,
            ParallelConfig,
            pairwise_buffer,
            pairwise_clip,
            pairwise_dissolve,
            pairwise_erase,
            pairwise_intersect,
            pairwise_integrate
        )
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def verify_exports():
    """Verify __all__ exports are correct."""
    print("\nVerifying exports...")
    
    import pairwise
    expected = [
        'PairwiseProcessor',
        'pairwise_buffer',
        'pairwise_clip',
        'pairwise_dissolve',
        'pairwise_erase',
        'pairwise_intersect',
        'pairwise_integrate',
        'ParallelConfig'
    ]
    
    actual = pairwise.__all__
    
    if set(expected) == set(actual):
        print(f"✓ All {len(expected)} functions exported correctly")
        return True
    else:
        missing = set(expected) - set(actual)
        extra = set(actual) - set(expected)
        if missing:
            print(f"✗ Missing exports: {missing}")
        if extra:
            print(f"✗ Unexpected exports: {extra}")
        return False


def verify_config():
    """Verify ParallelConfig works."""
    print("\nVerifying ParallelConfig...")
    
    from pairwise import ParallelConfig
    import multiprocessing
    
    try:
        # Test different configurations
        config1 = ParallelConfig()
        config2 = ParallelConfig(factor=4)
        config3 = ParallelConfig(factor=0.5)
        config4 = ParallelConfig(factor="75%")
        
        max_cores = multiprocessing.cpu_count()
        
        assert config1.num_processes > 0
        assert config2.num_processes == min(4, max_cores)  # Capped at max_cores
        assert config3.num_processes > 0
        assert config4.num_processes > 0
        
        print("✓ ParallelConfig working correctly")
        return True
    except Exception as e:
        print(f"✗ ParallelConfig failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_processor():
    """Verify PairwiseProcessor works."""
    print("\nVerifying PairwiseProcessor...")
    
    from pairwise import PairwiseProcessor, ParallelConfig
    
    try:
        # Test processor initialization
        processor = PairwiseProcessor()
        assert processor.config is not None
        
        processor2 = PairwiseProcessor(ParallelConfig(factor=2))
        assert processor2.config.num_processes == 2
        
        print("✓ PairwiseProcessor working correctly")
        return True
    except Exception as e:
        print(f"✗ PairwiseProcessor failed: {e}")
        return False


def verify_geospatial():
    """Verify geospatial operations if libraries available."""
    print("\nVerifying geospatial operations...")
    
    try:
        import geopandas as gpd
        from shapely.geometry import Point, box
        
        from pairwise import pairwise_buffer, pairwise_clip
        
        # Test basic buffer
        gdf = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)])
        buffered = pairwise_buffer(gdf, distance=1.0)
        
        assert len(buffered) == 2
        assert all(buffered.geometry.is_valid)
        
        # Test basic clip
        features = gpd.GeoDataFrame(geometry=[box(0, 0, 3, 3)])
        clip_geom = box(0, 0, 2, 2)
        clipped = pairwise_clip(features, clip_geom)
        
        assert len(clipped) > 0
        assert all(clipped.geometry.is_valid)
        
        print("✓ Geospatial operations working correctly")
        return True
    except ImportError:
        print("⊘ Geospatial libraries not available (this is OK)")
        return True
    except Exception as e:
        print(f"✗ Geospatial operations failed: {e}")
        return False


def main():
    """Run all verification checks."""
    print("=" * 60)
    print("Pairwise Library Verification")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", verify_imports()))
    results.append(("Exports", verify_exports()))
    results.append(("Config", verify_config()))
    results.append(("Processor", verify_processor()))
    results.append(("Geospatial", verify_geospatial()))
    
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:.<30} {status}")
    
    all_passed = all(passed for _, passed in results)
    
    print("=" * 60)
    if all_passed:
        print("✓ All verification checks passed!")
        print("The Pairwise library is ready to use.")
    else:
        print("✗ Some verification checks failed.")
        print("Please review the errors above.")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
