'''
run_friday.py -- Isolated real-data pipeline runner for the three Friday subset.

Overrides config path constants at module level before invoking main.main().
No project source files are modified. All outputs go to isolated directories.
'''
import sys, os

# --- 1. Override config paths before any pipeline module reads them ---
import src.config as config

_base = os.path.dirname(os.path.abspath(__file__))

config.RAW_DATA_DIR  = os.path.join(_base, 'data', 'raw_friday')
config.PROCESSED_DIR = os.path.join(_base, 'data', 'processed_friday')
config.MODELS_DIR    = os.path.join(_base, 'models_friday')
config.REPORTS_DIR   = os.path.join(_base, 'reports_friday')

print('RAW_DATA_DIR  =', config.RAW_DATA_DIR)
print('PROCESSED_DIR =', config.PROCESSED_DIR)
print('MODELS_DIR    =', config.MODELS_DIR)
print('REPORTS_DIR   =', config.REPORTS_DIR)
print()

# --- 2. Set sys.argv so main._parse_args() sees the desired arguments ---
sys.argv = ['main.py', '--algorithm', 'random_forest']

# --- 3. Run the pipeline ---
import main as pipeline

try:
    pipeline.main()
    print()
    print('Pipeline completed successfully.')
except SystemExit as e:
    code = int(e.code) if e.code is not None else 1
    if code == 0:
        print()
        print('Pipeline completed successfully (exit 0).')
    else:
        print()
        print('Pipeline exited with code:', code)
        sys.exit(code)
except Exception as e:
    print()
    print('Unhandled exception:', type(e).__name__, str(e))
    raise
