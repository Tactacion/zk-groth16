from setuptools import setup, find_packages

setup(
    name="zk_monet",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=1.8.0",
        "torchvision>=0.9.0",
        "numpy>=1.19.0",
        "matplotlib>=3.3.0",
        "pysnark>=0.3.0",
        "python-libsnark>=0.2.0",
        "tqdm>=4.60.0",
    ],
    author="Your Name",
    author_email="your.email@example.com",
    description="Implementation of ZK-MONet for polynomial neural networks with zero-knowledge proofs",
)