"""
cross_linker - 跨平台账号Link工具

使用方法:
    from cross_linker_skill import link_accounts

    result = await link_accounts("torvalds", source="Github", targets=["Linkedin", "X"])
    print(result)
"""

from .main import link_accounts

__version__ = "0.1.0"
__all__ = ["link_accounts"]
