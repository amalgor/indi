from setuptools import setup, find_packages
setup(
    name="pct_bench",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "torch>=2.3.0","numpy","scipy","tqdm"
    ],
)
