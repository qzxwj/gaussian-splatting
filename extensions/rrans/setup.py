from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension


setup(
    name="rrans_ext",
    ext_modules=[CppExtension("rrans_ext", ["rrans.cpp"], extra_compile_args=["-O3"])],
    cmdclass={"build_ext": BuildExtension},
)
