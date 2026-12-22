"""Запуск всех проверок.  Код возврата 0: все проверяемые числа статьи подтверждены."""
import subprocess
import sys

bad = 0
for name in ('theorem3', 'scalar', 'example1', 'example2', 'theorem4'):
    print(f'\n===== {name} =====', flush=True)
    bad += subprocess.call([sys.executable, f'{name}.py']) != 0
print('\nИТОГ:', 'все проверки пройдены' if not bad else f'ошибок: {bad}')
sys.exit(bad)
