"""
验证 SGLang 是否支持 parent_request_id 参数

运行方式：
    python tree_search/verify_sglang_prefix_sharing.py
"""
import asyncio
import inspect
import sys


def check_sglang_version():
    """检查 SGLang 版本"""
    try:
        import sglang
        version = getattr(sglang, '__version__', 'unknown')
        print(f"✓ SGLang version: {version}")
        return True
    except ImportError:
        print("✗ SGLang not installed")
        return False


def check_generate_signature():
    """检查 generate 方法的签名"""
    try:
        from verl.workers.rollout.sglang_rollout.sglang_rollout import AsyncSGLangRollout
        
        # 检查 generate_sequences 方法
        if hasattr(AsyncSGLangRollout, 'generate_sequences'):
            sig = inspect.signature(AsyncSGLangRollout.generate_sequences)
            print(f"✓ generate_sequences signature: {sig}")
            
            # 检查是否有 parent_request_id 参数
            params = sig.parameters
            if 'parent_request_id' in params:
                print("  ✓ Supports parent_request_id parameter")
                return True
            else:
                print("  ✗ Does NOT support parent_request_id parameter")
                print(f"  Available parameters: {list(params.keys())}")
                return False
        else:
            print("✗ generate_sequences method not found")
            return False
    except Exception as e:
        print(f"✗ Error checking signature: {e}")
        return False


def check_sglang_server_generate():
    """检查 SGLang server 的 generate 方法"""
    try:
        # 尝试导入 SGLang server 相关模块
        try:
            from sglang.srt.managers.schedule_batch import ScheduleBatch
            print("✓ Found ScheduleBatch class")
        except ImportError:
            print("  (ScheduleBatch not available, might be older version)")
        
        # 检查 sampling params
        from sglang.srt.sampling.sampling_params import SamplingParams
        sig = inspect.signature(SamplingParams.__init__)
        print(f"✓ SamplingParams signature: {sig}")
        
        return True
    except Exception as e:
        print(f"✗ Error checking SGLang server: {e}")
        return False


def check_radix_cache():
    """检查 RadixCache（prefix caching 的核心）"""
    try:
        from sglang.srt.managers.schedule_batch import RadixCache
        print("✓ RadixCache available (prefix caching supported)")
        return True
    except ImportError:
        try:
            from sglang.srt.mem_cache.radix_cache import RadixCache
            print("✓ RadixCache available (prefix caching supported)")
            return True
        except ImportError:
            print("✗ RadixCache not found (prefix caching might not be supported)")
            return False


def print_recommendations(has_sglang, has_parent_param, has_radix):
    """打印建议"""
    print("\n" + "=" * 60)
    print("Recommendations:")
    print("=" * 60)
    
    if not has_sglang:
        print("1. Install SGLang:")
        print("   pip install sglang[all]")
        return
    
    if has_radix and not has_parent_param:
        print("1. SGLang supports RadixCache but generate() doesn't expose parent_request_id")
        print("   Current implementation will fallback to standard generation")
        print("   This is EXPECTED behavior - prefix caching works automatically via RadixCache")
        print("\n2. TreeAwareLLMServerManager will still work, but without explicit parent passing")
        print("   - Sibling allocation helps with automatic prefix caching")
        print("   - Efficiency: ~70-80% (instead of ~90% with explicit parent)")
    
    elif has_parent_param:
        print("1. ✓ Full prefix sharing support detected!")
        print("   TreeAwareLLMServerManager will use explicit parent_request_id")
        print("   Expected efficiency: ~90%+")
    
    else:
        print("1. ⚠ Prefix caching support unclear")
        print("   The implementation will gracefully fallback to standard generation")
        print("   Expected efficiency: ~25-30% (no prefix caching)")
        print("\n2. Consider upgrading SGLang:")
        print("   pip install --upgrade sglang[all]")


def main():
    """主验证流程"""
    print("=" * 60)
    print("SGLang Prefix Sharing Verification")
    print("=" * 60)
    print()
    
    # 检查各项功能
    has_sglang = check_sglang_version()
    print()
    
    has_parent_param = False
    has_radix = False
    
    if has_sglang:
        has_parent_param = check_generate_signature()
        print()
        
        check_sglang_server_generate()
        print()
        
        has_radix = check_radix_cache()
        print()
    
    # 打印建议
    print_recommendations(has_sglang, has_parent_param, has_radix)
    
    print("\n" + "=" * 60)
    print("Verification Complete")
    print("=" * 60)
    
    # 返回状态码
    if has_sglang and (has_parent_param or has_radix):
        print("\n✓ Tree search with prefix caching is supported")
        return 0
    elif has_sglang:
        print("\n⚠ Tree search will work but without optimal prefix caching")
        return 1
    else:
        print("\n✗ SGLang not available")
        return 2


if __name__ == "__main__":
    sys.exit(main())

