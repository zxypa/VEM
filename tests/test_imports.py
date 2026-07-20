def test_imports():
    import metacalib_stal
    from metacalib_stal.logo_protocol import run_logo
    assert metacalib_stal.__version__ and callable(run_logo)

