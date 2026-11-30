'''
run_dashboard_friday.py -- Launch the Streamlit dashboard pointed at the Friday outputs.

Overrides config path constants before Streamlit imports the page modules,
then delegates to streamlit.web.cli.main() with the correct arguments.
No project source files are modified.
'''
import sys, os

# --- Override config paths before Streamlit loads any page module ---
import src.config as config
_base = os.path.dirname(os.path.abspath(__file__))
config.RAW_DATA_DIR  = os.path.join(_base, 'data', 'raw_friday')
config.PROCESSED_DIR = os.path.join(_base, 'data', 'processed_friday')
config.MODELS_DIR    = os.path.join(_base, 'models_friday')
config.REPORTS_DIR   = os.path.join(_base, 'reports_friday')

print('Dashboard paths:')
print('  PROCESSED_DIR:', config.PROCESSED_DIR)
print('  MODELS_DIR:   ', config.MODELS_DIR)
print('  REPORTS_DIR:  ', config.REPORTS_DIR)
print()

# --- Launch Streamlit programmatically so the config override stays in scope ---
from streamlit.web import cli as st_cli
app_path = os.path.join(_base, 'src', 'dashboard', 'app.py')
sys.argv = ['streamlit', 'run', app_path, '--server.headless', 'true']
st_cli.main()
