"""
Builds names_es.txt and names_es_100.txt from the public lists of first names in Spain (INE data):
https://github.com/marcboquet/spanish-names

- compound names are split ("MARIA CARMEN" -> "maria", "carmen")
- lowercase, one name per line, no duplicates
- only a-z and ñ (the source has no accents)
"""

import csv
import io
import re
import urllib.request

URL = 'https://raw.githubusercontent.com/marcboquet/spanish-names/master/'
CONNECTORS = {'de', 'del', 'el', 'la', 'las', 'los', 'y'}

rows = []
for filename in ['hombres.csv', 'mujeres.csv']:
  text = urllib.request.urlopen(URL + filename).read().decode('utf-8')
  rows += list(csv.DictReader(io.StringIO(text)))

# names_es.txt: every name (20+ people). names_es_100.txt: only names with 100+ people
for path, min_freq in [('names_es.txt', 20), ('names_es_100.txt', 100)]:
  names = set()
  for row in rows:
    if int(row['frec']) < min_freq:
      continue
    for part in row['nombre'].lower().split():
      if len(part) > 1 and part not in CONNECTORS and re.fullmatch('[a-zñ]+', part):
        names.add(part)
  with open(path, 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(sorted(names)) + '\n')
  print(len(names), 'names written to', path)
