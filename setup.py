from setuptools import setup, find_packages

setup(
    name="rl_control_humanoid",
    packages=find_packages(),
    install_requires=[
        "torch",
        "numpy",
        "mujoco",
        "pyyaml"
    ],
    vwersion="0.1.0",
)
