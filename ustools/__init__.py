"""A vendored subset of the official UltraSuite toolkit.

This is the real I/O + signal-processing code that ships with the UltraSuite dataset
(https://github.com/UltraSuite/ultrasuite-tools, Apache-2.0, © Aciel Eshky). We include
just the two modules this project uses — reading the raw files and the polar→Cartesian
("fan the scanlines out") transform — so you can use the dataset's own tools instead of
reinventing them.
See NOTICE.
"""
