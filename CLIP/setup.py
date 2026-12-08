from pathlib import Path

from setuptools import find_packages, setup


requirements = (Path(__file__).parent / "requirements.txt").read_text(encoding="utf-8")
setup(
    name="clip",
    version="1.0",
    author="OpenAI",
    packages=find_packages(exclude=["tests*"]),
    install_requires=requirements.splitlines(),
    include_package_data=True,
    extras_require={"dev": ["pytest"]},
)
