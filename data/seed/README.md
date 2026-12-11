# Seed themes: traditional Polish carols

Full sung verses — one per carol — as monophonic C-major transcriptions with
true onset/duration rhythms and a held tonic final. Use one with e.g.
`scherzo generate --seed-theme data/seed/lulajze-jezuniu.mid`.
Regenerate them all with `python scripts/make_carol_seeds.py`, which writes
these exact bytes from readable pitch lists (rests are sung breaths; the two
2/4 carols are barred as 4/4 since the engine meters verses in 3 or 4 beats).

## Copyright

Each melody below is a traditional Polish carol in the public domain:
anonymous authorship (17th-19th century) or texts by authors dead well over
a century (Karpinski 1792, Skarga d. 1612). The `.mid` files contain no
lyrics and no third-party arrangement — they are our own simplified
transcriptions of the traditional tunes, so they are safe to keep in this
public repo.

| File | Carol | Meter | Beats | Bars | Provenance |
| --- | --- | --- | --- | --- | --- |
| `lulajze-jezuniu.mid` | Lulajze Jezuniu | 3/4 | 72 | 24 | Anonymous lullaby-carol; text attested 1705, in print 1767; melody in Mioduszewski, Pastoralki i koledy (1843); quoted by Chopin in the B-minor Scherzo trio |
| `dzisiaj-w-betlejem.mid` | Dzisiaj w Betlejem | 3/4 | 78 | 26 | Anonymous, 17th c.; in Siedlecki's songbook, 1878; polonaise rhythm |
| `przybiezeli-do-betlejem.mid` | Przybiezeli do Betlejem | 4/4 | 48 | 12 | Anonymous, 17th c.; text in Zabczyc's Symfonie anielskie, 1631; melody in Mioduszewski (1843) and Siedlecki (1878); source meter 2/4, barred here as 4/4 |
| `bog-sie-rodzi.mid` | Bog sie rodzi | 3/4 | 49 | 17 | Text by F. Karpinski, Piesni nabozne (Suprasl, 1792); melody a traditional 16th-c. coronation polonaise, in Mioduszewski's Spiewnik koscielny (1838) |
| `wsrod-nocnej-ciszy.mid` | Wsrod nocnej ciszy | 4/4 | 40 | 10 | Anonymous, 18th/19th c.; in Mioduszewski's supplement, 1853; source meter 2/4, barred here as 4/4 |
| `w-zlobie-lezy.mid` | W zlobie lezy | 3/4 | 60 | 20 | Attributed to P. Skarga (d. 1612); polonaise-like melody in the Wladyslaw IV coronation-polonaise tradition, in the Staniatki and Franciscan cantionals |
