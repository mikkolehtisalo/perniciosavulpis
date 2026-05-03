.PHONY: stat-test

stat-test:
	cmake --build build -j
	cd tests/statistical && python3 -m pytest -v -s
