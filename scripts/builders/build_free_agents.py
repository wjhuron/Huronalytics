"""Build data/free_agents.json, the player set behind the site's Free Agents filter.

Three hand-kept sources, all in ~/Downloads by default:

  * the FanGraphs free-agent tracker for BASE_SEASON + 1 ({year}-free-agent-tracker*.xlsx). Every row counts EXCEPT the
    FA Likelihood values NOT_HAPPENING and PROBABLY_NOT_FA.
  * released.numbers and "elected fa.numbers", the transaction lists kept
    from scrapers/transactions.py output. Every row counts; a player on more
    than one list is kept once.

Only players with a 2026 MLB leaderboard row are kept (pitcher or hitter,
any MLB club or a 2TM..10TM combined row). A ROC-only player is dropped even
though he has AAA data: the filter is for players who played in MLB.

Players are matched by ID, never by name against the leaderboard (a name
match put a released Double-A Jacob Webb and a Triple-A shortstop Edwin Díaz
on the list as the MLB pitchers of the same names, 2026-10-09):

  * FanGraphs rows carry the FanGraphs `playerid`; the season's MLB leaders
    endpoint pairs it with the MLB id (xMLBAMID).
  * the transaction lists carry no id, so each row is looked up in the MLB
    transactions API on its own date, where the move names the person id.
    The name only picks the move out of that one day's list.

A row that gets no id is printed and left out, never guessed. Each player also carries his baseball age (June 30) in the season after BASE_SEASON, from
the MLB season lines in data/_proj/ (lines_*_{year}.json, the projection inputs), for the hidden Free
Agents page. Run it again after either Numbers file changes, then commit the JSON:

    python3 scripts/builders/build_free_agents.py

Hand decisions live by id in SIGNED, RETIRED, REMOVED, MLBPA_XXB and HAND_ADDED. To apply them with no source list on hand, and so without any
other list changes reaching the JSON:

    python3 scripts/builders/build_free_agents.py --overrides-only

To take players off the list by hand (a name as the list spells it, or an MLB id; several at once):

    python3 scripts/builders/build_free_agents.py --remove "Alex Vesia" 643289 --push

It adds each player to REMOVED in this file, rebuilds the JSON from the hand decisions, and with --push commits the two files and
pushes. A player on the AAA Free Agents tabs (data/aaa_free_agents.json) is found and removed the same way. The site reads the JSON directly, so the change is live at the push; no pipeline run is needed, unless the player is in ROLE_SP.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pipeline.fetch import TEAM_NAME_TO_ABBREV  # noqa: E402
from pipeline.utils import AAA_TEAMS  # noqa: E402

DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, 'free_agents.json')
AAA_OUT = os.path.join(DATA, 'aaa_free_agents.json')     # scripts/builders/build_aaa_free_agents.py
DOWNLOADS = os.path.expanduser('~/Downloads')

FG_EXCLUDE = {'NOT_HAPPENING', 'PROBABLY_NOT_FA'}
# Players who are signed, by MLB id: before reaching the market, or with a new team on the 2026/27 MLB Offseason
# sheet (per Wally 2026-11-03). A source list can still carry them (the FanGraphs tracker lags), so they are dropped by id.
SIGNED = {
    641835: 'Tim Mayza, extension with PHI (2026-10)',
    621097: 'Jacob Waguespack, re-signed with DET, MLB deal',
    605244: 'Aramis Garcia, re-signed with ARI, MiLB deal',
    660644: 'Vidal Bruján, ATL, MiLB deal',
    676369: 'Nelson Velázquez, Asia',
    675919: 'Nick Raquet, DET, MiLB deal',
    687957: 'Dustin Harris, SDP 40-man (selected 2026-08-24)',
    693459: 'Kyler Fedko, under contract per Wally 2026-11-05',
    676596: 'Josh Fleming, under contract per Wally 2026-11-05',
    642020: 'Chuckie Robinson, under contract per Wally 2026-11-05',
    680716: 'Jonathan Ornelas, under contract per Wally 2026-11-05',
    668974: 'Maverick Handley, under contract per Wally 2026-11-05',
    642546: 'Jonathan Hernández, under contract per Wally 2026-11-05',
    672335: 'Cionel Pérez, under contract per Wally 2026-11-05',
    682515: 'Logan Porter, under contract per Wally 2026-11-05',
    # Signed per the 2026/27 MLB Offseason sheet, read 2026-11-19 (a New Team next to the name, or a row in an MLB Signings /
    # MiLB Signings column; deals abroad count). scripts/research/projection/fa_offseason_sheet_sync.py lists them by id.
    681520: 'Antoine Kelly, CLE (MiLB)',
    641386: 'Ben Bowden, ATH (MiLB)',
    675448: 'Blake Hunt, MiLB signing with PHI',
    640459: 'Brian Navarreto, PHI (MiLB)',
    670280: 'David Bednar, NYY (MLB)',
    669160: 'Dustin May, CWS (MLB)',
    641941: 'Emilio Pagán, DET (MLB)',
    623465: 'Evan Phillips, ATL (MLB)',
    664129: 'Geoff Hartlieb, PHI (MiLB)',
    641343: 'Jake Bauers, BOS (MLB)',
    669270: 'Joel Kuhnel, NYM (MiLB)',
    681006: 'Josh Simpson, PHI (MiLB)',
    676480: 'José Barrero, BAL (MiLB)',
    664744: 'José Espada, MIN (MiLB)',
    678577: 'Junior Pérez, BAL (MiLB)',
    681432: 'Luke Little, ATH (MiLB)',
    663897: 'Luke Williams, ATL (MiLB)',
    680689: 'Lyon Richardson, SSG (KBO)',
    668820: 'Max Kranick, PHI (MiLB)',
    642133: 'Rowdy Tellez, Rakuten (NPB)',
    680777: 'Ryan Jeffers, MIN (MLB)',
    680802: 'Ryan Weiss, SDP (MLB)',
    671111: 'Sammy Peralta, LAA (MiLB)',
    543243: 'Sonny Gray, MIN (MLB)',
    669298: 'TJ Shook, COL (MiLB)',
    657612: 'Tim Hill, NYY (MLB)',
    663941: 'Tristan Beck, LG (KBO)',
    671289: 'Tyler Freeman, ATL (MiLB)',
    592826: 'Vince Velasquez, KCR (MiLB)',
    678576: 'Wilkin Ramos, ATH (MiLB)',
    # A New Team next to the name on the 2026/27 MLB Offseason sheet, read 2026-11-28 (all 30 tabs; per Wally, the New Team
    # cell alone decides). scripts/research/projection/fa_offseason_sheet_sync.py lists them by id.
    664761: 'Alec Bohm, KCR (MLB)',
    529017: 'Alexander Cornielle, TBR (MiLB)',
    622608: 'Antonio Senzatela, MIL (MLB)',
    669699: 'Braden Shewmake, MIL (MiLB)',
    608718: 'Brent Suter, NYY (MLB)',
    661531: 'Brian Serven, ATH (MiLB)',
    669369: 'Bryce Johnson, TEX (MiLB)',
    573204: 'Caleb Thielbar, KCR (MLB)',
    656212: 'Charlie Barnes, ATL (MiLB)',
    656849: 'David Peterson, COL (MLB)',
    678760: 'Eddys Leonard, NYM (MiLB)',
    676572: 'Eric Wagaman, LAD (MiLB)',
    656492: 'Foster Griffin, CLE (MLB)',
    642547: 'Freddy Peralta, BAL (MLB)',
    596142: 'Gary Sánchez, MIA (MLB)',
    673490: 'Ha-Seong Kim, DET (MLB)',
    665862: 'Jazz Chisholm Jr., TOR (MLB)',
    668941: 'JoJo Romero, SDP (MLB)',
    681146: 'Jonah Bride, HOU (MiLB)',
    642528: 'Jonathan Loáisiga, NYY (MLB)',
    592332: 'Kevin Gausman, DET (MLB)',
    656464: 'Kevin Ginkel, MIN (MLB)',
    663460: 'Kris Bubic, CLE (MLB)',
    681168: 'Luis Curvelo, WSH (MiLB)',
    673357: 'Luis Robert Jr., BAL (MLB)',
    680737: 'Michael Helman, ATL (MiLB)',
    656786: 'Parker Mushinski, ATL (MiLB)',
    663776: 'Patrick Sandoval, COL (MLB)',
    502671: 'Paul Goldschmidt, NYM (MLB)',
    663432: 'Tanner Rainey, Nippon-Ham (NPB)',
    669373: 'Tarik Skubal, NYM (MLB)',
    676680: 'Tom Cosgrove, WSH (MiLB)',
    669432: 'Trevor Rogers, CHC (MLB)',
    663886: 'Tyler Stephenson, CIN (MLB)',
    621438: 'Tyrone Taylor, CWS (MLB)',
    # In a MiLB Signings column of the offseason sheet with no row in a departure column (released in season), removed per
    # Wally 2026-11-28.
    594580: 'Sam Moll, CHC (MiLB)',
    467793: 'Carlos Santana, SEA (MiLB)',
}
# Retired, per Wally 2026-11-02. A source list can still carry them (the MLBPA XX(B) release did), so they are dropped by id.
RETIRED = {
    434378: 'Justin Verlander',
    489446: 'Kirby Yates',
    500743: 'Miguel Rojas',
    641820: 'Trey Mancini, per Wally 2026-11-05',
    641598: 'Mitch Garver, per Wally 2026-11-05',
}
# On the MLBPA XX(B) release of 2026-10-29 with a 2026 MLB row, added per Wally 2026-11-02. No source list above had them.
MLBPA_XXB = {
    621139: 'Brooks Kriske',
    605335: 'Brandon Leibrandt',
}
# Added by hand per Wally 2026-11-02: id -> (name, source). The first 14 have a 2026 MLB row and show no later deal in
# milb_transactions_master.csv, and the source is their last move there. The last two are his direct picks.
HAND_ADDED = {
    601713: ('Nick Pivetta', 'fangraphs'),     # removed 2026-11-30 on the sheet's New Team; restored 2026-12-01, the sheet shows him unsigned again
    544150: ('Albert Suárez', 'elected'),
    676480: ('José Barrero', 'elected'),
    623437: ('Justin Topa', 'elected'),
    642851: ('Austin Wynns', 'elected'),
    666201: ('Alek Manoah', 'released'),
    664068: ('Scott Kingery', 'released'),
    669145: ('Bruce Zimmermann', 'elected'),
    666185: ('Dylan Carlson', 'released'),
    666619: ('Gregory Santos', 'elected'),
    664192: ('Joey Lucchesi', 'released'),
    663609: ('Luken Baker', 'released'),
    605441: ('Yacksel Ríos', 'released'),
    669288: ('Daniel Johnson', 'released'),
    674370: ('Osvaldo Bido', 'released'),
    665750: ('Leody Taveras', 'hand'),
    596117: ('Garrett Stubbs', 'hand'),
    # On the Elected MLB FA, Elected MiLB FA or MLB-level Released columns of Wally's 2026/27 MLB Offseason sheet, 2026-11-03.
    656976: ('Pavin Smith', 'elected'),
    683155: ('Joey Estes', 'elected'),
    664129: ('Geoff Hartlieb', 'elected'),
    671286: ('Johnathan Rodríguez', 'elected'),
    661531: ('Brian Serven', 'elected'),
    683021: ('Michael Stefanic', 'elected'),
    680577: ('DaShawn Keirsey Jr.', 'elected'),
    677008: ('Heston Kjerstad', 'released'),
    650968: ('Yohel Pozo', 'elected'),
    682769: ('Eiberson Castellano', 'elected'),
    669298: ('TJ Shook', 'elected'),
    677060: ('Chad Stevens', 'elected'),
    667452: ('Corey Julks', 'elected'),
    676694: ('Jake Meyers', 'elected'),
    656638: ('Alex Lange', 'elected'),
    665861: ('Sebastián Rivero', 'elected'),
    640459: ('Brian Navarreto', 'elected'),
    676604: ('Tyler Zuber', 'elected'),
    687287: ('Patrick Monteverde', 'elected'),
    657649: ('Jared Koenig', 'elected'),
    669060: ('Bryse Wilson', 'elected'),
    656484: ('Tristan Gray', 'elected'),
    693306: ('Aaron Sabato', 'elected'),
    665506: ('Cristian Pache', 'elected'),
    676572: ('Eric Wagaman', 'elected'),
    681006: ('Josh Simpson', 'elected'),
    642215: ('Weston Wilson', 'elected'),
    669717: ('Will Wilson', 'elected'),
    621550: ('Patrick Wisdom', 'elected'),
    671345: ('Jason Foley', 'elected'),
    663941: ('Tristan Beck', 'released'),
    657424: ('Matt Gage', 'elected'),
    678545: ('Osleivis Basabe', 'elected'),
    668800: ('Andrew Knizner', 'elected'),
    669270: ('Joel Kuhnel', 'elected'),
    663611: ('Nick Madrigal', 'elected'),
    669169: ('Jonathan Heasley', 'elected'),
    663992: ('Richard Lovelady', 'elected'),
    676571: ('PJ Poulin', 'elected'),
    # On released.numbers or elected fa.numbers with a 2026 MLB row, per Wally 2026-11-05. The full build also reaches them; here for --overrides-only.
    687849: ('Zak Kent', 'released'),
    667463: ('John King', 'elected'),
    606992: ('Eric Haase', 'elected'),
    628451: ('Andy Ibáñez', 'elected'),
    686894: ('Joey Wiemer', 'elected'),
    689520: ('Cody Laweryson', 'elected'),
    672279: ('Michael Siani', 'elected'),
    672284: ('Jarred Kelenic', 'elected'),
    678760: ('Eddys Leonard', 'elected'),
    666931: ('Jared Oliva', 'elected'),
    628708: ('Yunior Marte', 'released'),
    663465: ('Kolby Allard', 'elected'),
    506702: ('Sandy León', 'elected'),
    624512: ('Reese McGuire', 'elected'),
    641312: ('Shaun Anderson', 'elected'),
    592826: ('Vince Velasquez', 'elected'),
    605218: ('Carl Edwards Jr.', 'elected'),
    640492: ('José Azócar', 'elected'),
    666464: ('Jerar Encarnacion', 'elected'),
    681806: ('Andrew Wantz', 'elected'),
    644433: ('Chadwick Tromp', 'elected'),
    647315: ('Zach Pop', 'elected'),
    669256: ('Nick Solak', 'elected'),
    685005: ('Christian Roa', 'elected'),
    656413: ('Stuart Fairchild', 'elected'),
    640454: ('Matt Krook', 'elected'),
    656212: ('Charlie Barnes', 'elected'),
    675659: ('Greg Jones', 'elected'),
    669699: ('Braden Shewmake', 'elected'),
    606965: ('Chris Devenski', 'elected'),
    669212: ('Eli Morgan', 'elected'),
    676760: ('Ron Marinaccio', 'elected'),
    671083: ('Buddy Kennedy', 'elected'),
    680573: ('Simeon Woods Richardson', 'elected'),
    641386: ('Ben Bowden', 'elected'),
    688497: ('Taylor Rashi', 'elected'),
    665856: ('Jair Camargo', 'elected'),
    664744: ('Jose Espada', 'elected'),
    676051: ('Codi Heuer', 'elected'),
    656457: ('Tyler Gilbert', 'elected'),
    678577: ('Junior Perez', 'elected'),
    671155: ('Ivan Johnson', 'elected'),
    671655: ('George Valera', 'elected'),
    678368: ('Valente Bellozo', 'elected'),
    666397: ('Edouard Julien', 'elected'),
    605353: ('Vimael Machín', 'elected'),
    624522: ('Keegan Thompson', 'elected'),
    669360: ('Trei Cruz', 'elected'),
    681546: ('James Outman', 'elected'),
    675989: ('Cody Bolton', 'elected'),
    681432: ('Luke Little', 'elected'),
    683079: ('Omar Martinez', 'elected'),
    608344: ('Cole Irvin', 'elected'),
    678225: ('Jihwan Bae', 'elected'),
    682641: ('Luis Matos', 'elected'),
    656577: ('Alex Jackson', 'elected'),
    675540: ('Xzavion Curry', 'elected'),
    676910: ('Matt Seelinger', 'elected'),
    670871: ('Guillo Zuñiga', 'elected'),
    529017: ('Alexander Cornielle', 'elected'),
    672642: ('Steward Berroa', 'elected'),
    662144: ('Brian Keller', 'elected'),
    669369: ('Bryce Johnson', 'elected'),
    686823: ('Will Brennan', 'elected'),
    678576: ('Wilkin Ramos', 'elected'),
    646242: ('Jhonathan Díaz', 'elected'),
    682445: ('Domingo Gonzalez', 'elected'),
    656582: ('Connor Joe', 'elected'),
    663884: ('Nolan Kingham', 'elected'),
    681168: ('Luis Curvelo', 'elected'),
    680737: ('Michael Helman', 'elected'),
    681084: ('Tanner Andrews', 'elected'),
    663662: ('Daz Cameron', 'elected'),
    669310: ('CJ Van Eyk', 'elected'),
    676680: ('Tom Cosgrove', 'elected'),
    686610: ('Ken Waldichuk', 'elected'),
    # Released, unsigned, with a 2026 MLB row on the offseason sheet read 2026-11-19 (per Wally: everyone who elected MLB or
    # MiLB free agency or was released, has MLB time and did not sign anywhere).
    677161: ('Zack Kelly', 'released'),
    693312: ('Kyle Nicolas', 'released'),
    # Elected MLB FA/Non-tendered on 2026-11-20 with no New Team and a 2026 MLB row, on the offseason sheet read 2026-11-28
    # (per Wally: anyone in a departure column with no New Team is kept or added). De La Cruz was in SIGNED
    # (under contract, 2026-11-05) until PHI non-tendered him.
    672356: ('Gabriel Arias', 'elected'),
    676130: ('José Buttó', 'elected'),
    518585: ('Fernando Cruz', 'elected'),
    650559: ('Bryan De La Cruz', 'elected'),
    681807: ('David Fry', 'elected'),
    669357: ('Nolan Gorman', 'elected'),
    543238: ('Anthony Gose', 'elected'),
    680686: ('Josiah Gray', 'elected'),
    675627: ('Michael Grove', 'elected'),
    623474: ('Jimmy Herget', 'elected'),
    664728: ('Kyle Isbel', 'elected'),
    675916: ('James Karinchak', 'elected'),
    663616: ('Trevor Larnach', 'elected'),
    683232: ('Nick Mears', 'elected'),
    641927: ('Bailey Ober', 'elected'),
    687223: ('Carson Palmquist', 'elected'),
    670042: ('Luke Raley', 'elected'),
    681799: ('Ethan Roberts', 'elected'),
    697811: ('Dylan Ross', 'elected'),
    676914: ('Davis Schneider', 'elected'),
    676664: ('JP Sears', 'elected'),
    642121: ('Cole Sulser', 'elected'),
    666211: ('Taylor Trammell', 'elected'),
    663837: ('Matt Vierling', 'elected'),
    670242: ('Matt Wallner', 'elected'),
    686796: ('Blake Walston', 'elected'),
    657136: ('Connor Wong', 'elected'),
}
# Removed by hand per Wally. A source list can still carry them, so they are dropped by id.
REMOVED = {
    623454: 'Drew Anderson',
    657675: 'Rudy Martin Jr., per Wally 2026-11-05',
    687134: 'Bradley Blalock, per Wally 2026-11-05',
    666624: 'Christopher Morel, per Wally 2026-11-28 (non-tendered by NYM 2026-11-20, no New Team on the offseason sheet)',
    683079: 'Omar Martinez, per Wally 2026-11-28',
    641816: 'Tyler Mahle, per Wally 2026-11-28',
    643289: 'Mauricio Dubón, per Wally 2026-11-28',
    607259: 'Nick Martinez, per Wally 2026-11-28',
    656288: 'Griffin Canning, per Wally 2026-11-28 (he keeps his stated SP role for hpWAR: ROLE_SP)',
    670970: 'Adrian Morejon, per Wally 2026-11-28',
    681911: 'Alex Vesia, per Wally 2026-11-28',
    624641: 'Edmundo Sosa, per Wally 2026-11-29 (New Team on the offseason sheet)',
    642232: 'Ryan Yarbrough, per Wally 2026-11-29 (New Team on the offseason sheet)',
    641401: 'Connor Brogdon, per Wally 2026-11-29 (New Team on the offseason sheet)',
    665750: 'Leody Taveras, per Wally 2026-11-29 (New Team on the offseason sheet)',
    628451: 'Andy Ibáñez, per Wally 2026-11-29 (New Team on the offseason sheet, read 2026-11-29)',
    656775: 'Cedric Mullins, per Wally 2026-11-29 (New Team on the offseason sheet, read 2026-11-29)',
    660853: 'Enyel De Los Santos, per Wally 2026-11-29 (New Team on the offseason sheet, read 2026-11-29)',
    623474: 'Jimmy Herget, per Wally 2026-11-29 (New Team on the offseason sheet, read 2026-11-29)',
    670042: 'Luke Raley, per Wally 2026-11-29 (New Team on the offseason sheet, read 2026-11-29)',
    684007: 'Shota Imanaga, per Wally 2026-11-29 (New Team on the offseason sheet, read 2026-11-29)',
    666619: 'Gregory Santos, per Wally 2026-11-29 (DET MiLB Signings on the offseason sheet, no departure row; per Wally 2026-11-29)',
    686796: 'Blake Walston, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    650556: 'Bryan Abreu, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    650559: 'Bryan De La Cruz, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    641656: 'Ian Hamilton, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    545121: 'Ildemaro Vargas, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    606303: 'Joel Payamps, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    445276: 'Kenley Jansen, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    650333: 'Luis Arraez, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    650633: 'Michael King, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    673548: 'Seiya Suzuki, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    669456: 'Shane Bieber, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    664034: 'Ty France, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    677161: 'Zack Kelly, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30)',
    642121: 'Cole Sulser, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (second read))',
    657136: 'Connor Wong, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (second read))',
    643396: 'Isiah Kiner-Falefa, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (second read))',
    676664: 'JP Sears, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (second read))',
    663559: 'Bailey Falter, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    687223: 'Carson Palmquist, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    605280: 'Clay Holmes, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    662139: 'Daulton Varsho, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    697811: 'Dylan Ross, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    650402: 'Gleyber Torres, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    571510: 'Matthew Boyd, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    621112: 'Paul Blackburn, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    656976: 'Pavin Smith, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    657656: 'Ramón Laureano, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    595345: 'Steven Okert, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    666181: 'Will Benson, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    694350: 'Zach Brzykcy, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    670097: 'Zack Short, per Wally 2026-11-30 (New Team on the offseason sheet, read 2026-11-30 (third read))',
    641793: 'Zack Littell, per Wally 2026-11-30 (TBR MiLB Signings on the offseason sheet, no departure row; per Wally 2026-11-30)',
    650644: 'Aaron Civale, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    544150: 'Albert Suárez, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    518886: 'Craig Kimbrel, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    605488: 'Jeffrey Springs, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    664774: 'LaMonte Wade Jr., per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    664702: 'Myles Straw, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    687287: 'Patrick Monteverde, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    664126: 'Pete Fairbanks, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    545341: 'Randal Grichuk, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    666211: 'Taylor Trammell, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    645302: 'Victor Robles, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    650968: 'Yohel Pozo, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    660162: 'Yoán Moncada, per Wally 2026-12-01 (Signed on the offseason sheet, read 2026-12-01)',
    657265: 'Peter Strzelecki, per Wally 2026-12-01 (per Wally 2026-12-01; Strzelecki and Eder are in a MiLB Signings column of the offseason sheet)',
    671109: 'Jake Eder, per Wally 2026-12-01 (per Wally 2026-12-01; Strzelecki and Eder are in a MiLB Signings column of the offseason sheet)',
    647336: 'Michael Soroka, per Wally 2026-12-01 (per Wally 2026-12-01; Strzelecki and Eder are in a MiLB Signings column of the offseason sheet)',
    669145: 'Bruce Zimmermann, per Wally 2026-12-01 (per Wally 2026-12-01; Zimmermann is in the COL MiLB Signings column of the offseason sheet)',
    681799: 'Ethan Roberts, per Wally 2026-12-01 (per Wally 2026-12-01; Zimmermann is in the COL MiLB Signings column of the offseason sheet)',
    607455: 'Anthony Banda, per Wally 2026-12-01 (signed on the offseason sheet, read 2026-12-01)',
    676914: 'Davis Schneider, per Wally 2026-12-01 (signed on the offseason sheet, read 2026-12-01)',
    601713: 'Nick Pivetta, per Wally 2026-12-01 (signed on the offseason sheet, read 2026-12-01)',
    642759: 'Julian Fernández, per Wally 2026-12-01 (per Wally 2026-12-01; DET MiLB Signings column of the offseason sheet, name-only match)',
    686610: 'Ken Waldichuk, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    543238: 'Anthony Gose, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    671083: 'Buddy Kennedy, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    669310: 'CJ Van Eyk, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    608032: 'Carlos Estévez, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    677060: 'Chad Stevens, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    608650: 'Dietrich Enns, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    682769: 'Eiberson Castellano, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    671655: 'George Valera, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    675659: 'Greg Jones, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    665856: 'Jair Camargo, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    664875: 'Justin Lawrence, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    677870: 'Leo Jiménez, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    650859: 'Luis Rengifo, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    547184: 'Michael Kelly, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    670156: 'Miles Mastrobuoni, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    683232: 'Nick Mears, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    686554: 'Oliver Dunn, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    664731: 'P.J. Higgins, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    676568: 'Ricky Vanasco, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    672642: 'Steward Berroa, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    670770: 'TJ Friedl, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    623381: 'Thomas Pannone, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    656484: 'Tristan Gray, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    676604: 'Tyler Zuber, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    670090: 'Wyatt Mills, per Wally 2026-12-02 (signed on the offseason sheet, read 2026-12-02)',
    668834: 'Easton McGee, Hiroshima (NPB), per Wally 2026-12-10 (signed on the offseason sheet, read 2026-12-10)',
    694363: 'Jared Shuster, Yakult (NPB), per Wally 2026-12-10 (signed on the offseason sheet, read 2026-12-10)',
    606115: 'Orlando Arcia, CIN (MiLB), per Wally 2026-12-10 (signed on the offseason sheet, read 2026-12-10)',
    664238: 'Dylan Moore, DET (MiLB), per Wally 2026-12-11 (signed on the offseason sheet, read 2026-12-11)',
    683155: 'Joey Estes, DET (MiLB), per Wally 2026-12-11 (signed on the offseason sheet, read 2026-12-11)',
    621366: 'Ryan Borucki, TBR (MiLB), per Wally 2026-12-11 (signed on the offseason sheet, read 2026-12-11)',
    680573: 'Simeon Woods Richardson, MIL (MiLB), per Wally 2026-12-11 (signed on the offseason sheet, read 2026-12-11)',
    672578: 'Carlos Hernández, Yokohama (NPB), per Wally 2026-12-12 (signed on the offseason sheet, read 2026-12-12)',
    606160: 'Rafael Montero, NYM (MiLB), per Wally 2026-12-12 (signed on the offseason sheet, read 2026-12-12; hand-added in SEASON_RELEASED, so no New Team cell)',
    596103: 'Austin Slater, KCR (MiLB), per Wally 2026-12-14 (signed on the offseason sheet, read 2026-12-14)',
    669360: 'Trei Cruz, COL (MiLB), per Wally 2026-12-14 (signed on the offseason sheet, read 2026-12-14)',
    647315: 'Zach Pop, ARI (MiLB), per Wally 2026-12-14 (signed on the offseason sheet, read 2026-12-14)',
    702352: 'Spencer Bivens, Doosan (KBO), per Wally 2026-12-14 (signed on the offseason sheet, read 2026-12-14; was in LOCKOUT_LIMBO, his sheet row has no date)',
    685005: 'Christian Roa, KCR (MiLB), per Wally 2026-12-15 (signed on the offseason sheet, read 2026-12-15)',
    689520: 'Cody Laweryson, MIL (MiLB), per Wally 2026-12-15 (signed on the offseason sheet, read 2026-12-15)',
    669212: 'Eli Morgan, NYY (MiLB), per Wally 2026-12-15 (signed on the offseason sheet, read 2026-12-15)',
    623437: 'Justin Topa, KCR (MiLB), per Wally 2026-12-15 (signed on the offseason sheet, read 2026-12-15)',
    622694: 'Elieser Hernández, ATL (MiLB), per Wally 2026-12-16 (signed on the offseason sheet, read 2026-12-16)',
    683021: 'Michael Stefanic, TEX (MiLB), per Wally 2026-12-17 (signed on the offseason sheet, read 2026-12-17)',
    656577: 'Alex Jackson, TOR (MiLB), per Wally 2026-12-18 (signed on the offseason sheet, read 2026-12-18)',
    671286: 'Johnathan Rodríguez, PHI (MiLB), per Wally 2026-12-18 (signed on the offseason sheet, read 2026-12-18)',
    686823: 'Will Brennan, CIN (MiLB), per Wally 2026-12-18 (signed on the offseason sheet, read 2026-12-18)',
    666397: 'Edouard Julien, NC (KBO), per Wally 2026-12-18 (signed on the offseason sheet, read 2026-12-18)',
    669060: 'Bryse Wilson, CIN (MiLB), per Wally 2026-12-19 (signed on the offseason sheet, read 2026-12-19)',
    675989: 'Cody Bolton, CHC (MiLB), per Wally 2026-12-19 (signed on the offseason sheet, read 2026-12-19)',
    665506: 'Cristian Pache, NYM (MiLB), per Wally 2026-12-19 (signed on the offseason sheet, read 2026-12-19)',
    680704: 'Nick Sandlin, ATL (MiLB), per Wally 2026-12-19 (signed on the offseason sheet, read 2026-12-19)',
    688497: 'Taylor Rashi, NYY (MiLB), per Wally 2026-12-19 (signed on the offseason sheet, read 2026-12-19)',
    662144: 'Brian Keller, PHI (MiLB), per Wally 2026-12-22 (signed on the offseason sheet, read 2026-12-22)',
    669920: 'Jason Alexander, NC (KBO), per Wally 2026-12-22 (signed on the offseason sheet, read 2026-12-22)',
    547179: 'Michael Lorenzen, per Wally 2026-12-22 (not on the offseason sheet: elected free agency 2026-09-21, before the sheet starts)',
    677008: 'Heston Kjerstad, LAD (MiLB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    681546: 'James Outman, STL (MiLB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    605154: 'John Brebbia, ATH (MiLB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    663465: 'Kolby Allard, CIN (MiLB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    642152: 'Lou Trivino III, PHI (MiLB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    670242: 'Matt Wallner, Hanshin (NPB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    621550: 'Patrick Wisdom, Hanshin (NPB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    656413: 'Stuart Fairchild, Hanwha (KBO), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    608372: 'Tomoyuki Sugano, Yomiuri (NPB), per Wally 2026-12-25 (signed on the offseason sheet, read 2026-12-25)',
    608344: 'Cole Irvin, SDP (MiLB), per Wally 2026-12-26 (signed on the offseason sheet, read 2026-12-26)',
    682445: 'Domingo González, PHI (MiLB), per Wally 2026-12-26 (signed on the offseason sheet, read 2026-12-26)',
    646242: 'Jhonathan Díaz, TOR (MiLB), per Wally 2026-12-26 (signed on the offseason sheet, read 2026-12-26)',
    693312: 'Kyle Nicolas, Orix (NPB), per Wally 2026-12-26 (signed on the offseason sheet, read 2026-12-26)',
    665861: 'Sebastián Rivero, DET (MiLB), per Wally 2026-12-26 (signed on the offseason sheet, read 2026-12-26)',
}
# Role stated by hand, per Wally 2026-11-28: these pitchers read SP on the Free Agents tab and take the starter hpWAR
# (scripts/builders/build_hpwar.py reads `role` from the JSON), although under half of their 2026 games were starts. The
# season leaderboard keeps the role from the games played. One home: this dict.
# A pitcher taken off the list stays here if his projection must stay a starter's (Canning, 2026-11-28): the JSON's top-level
# `statedRoles` carries every id in this dict, on the list or not, and build_hpwar.py reads that; `role` on a player is the tab label.
# Players who are NOT free agents, shown on the Free Agents tabs by hand (per Wally 2026-12-02): each was designated for
# assignment and stays in that state for the length of the lockout. id -> (name, organization, position). The MLB list
# takes the ones with a 2026 MLB row; scripts/builders/build_aaa_free_agents.py takes the ones with 2026 Triple-A data and
# reads the organization and position from here. The organization is the club in the MLB people feed on 2026-12-02.
# SIGNED, RETIRED and REMOVED still win, so `--remove` takes one off both lists.
LOCKOUT_LIMBO = {
    666126: ('Carlos Cortes', 'ATH', 'RF'),
    681909: ('Justin Dean', 'CHC', 'CF'),
    686678: ('Chase Solesky', 'CIN', 'RHP'),
    687606: ('Paxton Schultz', 'CIN', 'RHP'),
    680604: ('Blas Castaño', 'COL', 'RHP'),
    669724: ('Brenan Hanifee', 'DET', 'RHP'),
    702352: ('Spencer Bivens', 'KCR', 'RHP'),
    691947: ('Ronan Kopp', 'LAD', 'LHP'),
    684049: ('Brandan Bidois', 'MIA', 'RHP'),
    687721: ('Cameron Weston', 'MIA', 'RHP'),
    681810: ('Austin Warren', 'NYM', 'RHP'),
    690440: ('Bradley Hanner', 'NYY', 'RHP'),
    682997: ('Tyler Callihan', 'PIT', 'LF'),
    669398: ('Gage Workman', 'SDP', '3B'),
    693409: ('César Prieto', 'STL', '3B'),
    663362: ('Matt Waldron', 'WSH', 'RHP'),
    697812: ('Joe Rock', 'ATH', 'LHP'),
    691548: ('Rolddy Muñoz', 'ATL', 'RHP'),
    686551: ('Christian Cairo', 'TOR', 'SS'),
    804556: ('Braden Nett', 'BAL', 'RHP'),
    689225: ('Beau Brieske', 'DET', 'RHP'),
    691907: ('Tsung-Che Cheng', 'DET', 'SS'),
    687765: ('Mitch Spence', 'KCR', 'RHP'),
    814305: ('Yunior Tur', 'NYM', 'RHP'),         # per Wally 2026-12-02: designated by the Mets 2026-11-25, after the waiver claim from ATH
}
LIMBO_SOURCE = 'dfa-limbo'
ROLE_SP = {
    650644: 'Aaron Civale',
    615698: 'Cal Quantrill',
    607200: 'Erick Fedde',
    656288: 'Griffin Canning',
    571945: 'Miles Mikolas',
    680573: 'Simeon Woods Richardson',
}
BASE_SEASON = 2026          # the season just played; ages are for BASE_SEASON + 1
PITCHER_POS = {'P', 'SP', 'RP', 'RHP', 'LHP'}
SUFFIX = re.compile(r'\b(jr|sr|ii|iii|iv)\b')


def norm_name(name):
    """'García Jr., Luis' and 'Luis Garcia' both become 'luis garcia'."""
    name = (name or '').strip()
    if ',' in name:
        last, first = name.split(',', 1)
        name = first.strip() + ' ' + last.strip()
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    name = name.lower().replace('.', '').replace('-', ' ').replace("'", '')
    name = SUFFIX.sub('', name)
    return ' '.join(name.split())


def is_pitcher_pos(pos):
    return any(p.strip().upper() in PITCHER_POS for p in (pos or '').split('/'))


def mlb_index():
    """mlbId -> {name, teams, pitcher, hitter} for every 2026 MLB row."""
    idx = {}
    for fname, side in (('pitcher_leaderboard_rs.json', 'pitcher'),
                        ('hitter_leaderboard_rs.json', 'hitter')):
        with open(os.path.join(DATA, fname)) as f:
            rows = json.load(f)
        for r in rows:
            if r['team'] in AAA_TEAMS:
                continue
            p = idx.setdefault(r['mlbId'], {'name': r[side], 'teams': set(),
                                            'pitcher': False, 'hitter': False})
            p[side] = True
            p['teams'].add(r['team'])
    by_name = {}
    for mid, p in idx.items():
        by_name.setdefault(norm_name(p['name']), []).append(mid)
    return idx, by_name


def birth_dates():
    """mlbId -> 'yyyy-mm-dd' from the season lines, most recent season first."""
    out = {}
    for y in range(BASE_SEASON, BASE_SEASON - 3, -1):
        for kind in ('pitching', 'hitting'):
            path = os.path.join(DATA, '_proj', f'lines_{kind}_{y}.json')
            if not os.path.exists(path):
                continue
            with open(path) as f:
                for r in json.load(f):
                    if r.get('birth') and r['id'] not in out:
                        out[r['id']] = r['birth']
    if not out:
        sys.exit('No season lines in data/_proj/; run scripts/research/projection/pull_season_lines.py first.')
    return out


def baseball_age(birth, season):
    y, m, d = (int(x) for x in birth.split('-'))
    return season - y - (1 if (m, d) > (6, 30) else 0)


def fangraphs_ids(season):
    """FanGraphs playerid (str) -> MLB id, from the season's MLB leaders rows."""
    from pipeline import fg_overrides as F
    out = {}
    for stats in ('bat', 'pit'):
        url = (f'{F.FG_API}?pos=all&stats={stats}&lg=all&qual=0&type=1'
               f'&season={season}&seasonEnd={season}&ind=0&pageitems=5000&pagenum=1')
        try:
            rows = F._http_get_json(url).get('data', [])
        except (OSError, ValueError) as e:
            sys.exit(f'FanGraphs {stats} leaders fetch failed ({e}); nothing written. '
                     f'The tracker rows cannot be matched by id without it.')
        if len(rows) < 300:
            sys.exit(f'FanGraphs {stats} leaders returned only {len(rows)} rows; nothing written.')
        for r in rows:
            if r.get('playerid') is not None and r.get('xMLBAMID') is not None:
                out[str(r['playerid'])] = int(r['xMLBAMID'])
    return out


def transaction_ids(dates):
    """{(date, normalized name): {person ids}} from the MLB transactions API for
    the given yyyy-mm-dd dates (one request per month touched)."""
    import urllib.request
    out = {}
    months = sorted({d[:7] for d in dates})
    for m in months:
        ds = sorted(d for d in dates if d[:7] == m)
        url = ('https://statsapi.mlb.com/api/v1/transactions'
               f'?startDate={ds[0]}&endDate={ds[-1]}')
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                tx = json.load(r).get('transactions', [])
        except (OSError, ValueError) as e:
            sys.exit(f'MLB transactions fetch failed for {m} ({e}); nothing written.')
        for t in tx:
            person = t.get('person') or {}
            if person.get('id') is None:
                continue
            for d in {t.get('date'), t.get('effectiveDate')} - {None}:
                out.setdefault((d, norm_name(person.get('fullName'))), set()).add(person['id'])
    return out


def resolve_transaction(row, tx_ids, idx):
    """Return (mlbId, None) or (None, reason) for a released / elected row."""
    ids = tx_ids.get((row['date'], norm_name(row['name'])))
    if not ids:
        return None, 'no transaction on that date'
    if len(ids) > 1:
        return None, 'ambiguous: ' + ', '.join(str(i) for i in sorted(ids))
    mid = next(iter(ids))
    return (mid, None) if mid in idx else (None, 'no 2026 MLB row')


def read_fangraphs(path):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
    rows = ws.iter_rows(values_only=True)
    hdr = list(next(rows))
    need = ('Name', 'FA Likelihood', 'Pos', 'Prev Team', 'playerid')
    missing = [h for h in need if h not in hdr]
    if missing:
        sys.exit(f'{path}: missing column(s) {missing}. Re-export the FanGraphs tracker.')
    col = {h: hdr.index(h) for h in need}
    out = []
    for r in rows:
        if not r[col['Name']]:
            continue
        out.append({'name': r[col['Name']], 'status': r[col['FA Likelihood']],
                    'pos': r[col['Pos']], 'team': r[col['Prev Team']],
                    'fgId': str(r[col['playerid']]).strip() if r[col['playerid']] is not None else ''})
    return out


def read_numbers(path, tmpdir):
    """Export a .numbers file to CSV through Numbers.app, then read it."""
    import csv
    dest = os.path.join(tmpdir, os.path.basename(path) + '.csv')
    script = (f'tell application "Numbers"\n'
              f'set d to open POSIX file "{path}"\n'
              f'export d to POSIX file "{dest}" as CSV\n'
              f'close d saving no\n'
              f'end tell')
    res = subprocess.run(['osascript', '-e', script], capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(dest):
        sys.exit(f'{path}: Numbers export failed: {res.stderr.strip()}')
    with open(dest, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if rows and not {'Player', 'Position', 'Team'} <= set(rows[0]):
        sys.exit(f'{path}: expected Player, Position and Team columns, got {list(rows[0])}')
    return [{'name': r['Player'], 'pos': r['Position'],
             'team': TEAM_NAME_TO_ABBREV.get(r['Team'], r['Team']),
             'date': r.get('Date', '')} for r in rows if r.get('Player')]


def newest(pattern):
    hits = sorted(glob.glob(os.path.join(DOWNLOADS, pattern)), key=os.path.getmtime)
    return hits[-1] if hits else None


def write_out(players):
    """Stamp ages and write the JSON atomically. Returns the count with no birth date."""
    births = birth_dates()
    no_birth = 0
    off_list = [n for mid, n in ROLE_SP.items() if mid not in players]
    if off_list:
        print(f'ROLE_SP pitchers who are not on the list (starter hpWAR kept through statedRoles, no tab label): {off_list}')
    for mid, e in players.items():
        b = births.get(mid)
        e['age'] = baseball_age(b, BASE_SEASON + 1) if b else None
        if mid in ROLE_SP:
            e['role'] = 'SP'
        else:
            e.pop('role', None)
        no_birth += b is None
    out = {'generatedAt': date.today().isoformat(), 'ageSeason': BASE_SEASON + 1,
           'statedRoles': {str(mid): 'SP' for mid in sorted(ROLE_SP)},
           'players': sorted(players.values(), key=lambda e: e['mlbId'])}
    fd, tmp_path = tempfile.mkstemp(dir=DATA, suffix='.json')
    with os.fdopen(fd, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write('\n')
    os.replace(tmp_path, OUT)
    return no_birth


def limbo_for_mlb_list(idx):
    """[(id, name)] of the LOCKOUT_LIMBO players the MLB list takes: a 2026 MLB row, and no later decision against him.
    A player with no MLB row is named and left off; he can still be on the AAA tabs."""
    out = []
    for mid, (name, _org, _pos) in LOCKOUT_LIMBO.items():
        if mid in SIGNED or mid in RETIRED or mid in REMOVED:
            continue
        if mid not in idx:
            print(f'LOCKOUT_LIMBO {name} ({mid}) has no 2026 MLB row; he is not on the MLB list.')
            continue
        out.append((mid, name))
    return out


def overrides_only():
    """Apply SIGNED, RETIRED, REMOVED, MLBPA_XXB and HAND_ADDED to the current JSON, reading no source list."""
    idx, _by_name = mlb_index()
    with open(OUT) as f:
        players = {e['mlbId']: e for e in json.load(f)['players']}
    n0 = len(players)
    for mid in list(players):
        if mid in SIGNED or mid in RETIRED or mid in REMOVED:
            print(f'removed {players.pop(mid)["name"]} ({mid})')
    for mid in MLBPA_XXB:
        if mid not in idx:
            sys.exit(f'MLBPA_XXB {MLBPA_XXB[mid]} ({mid}) has no 2026 MLB row; nothing written.')
        if mid not in players:
            players[mid] = {'mlbId': mid, 'name': idx[mid]['name'], 'sources': ['mlbpa']}
            print(f'added {idx[mid]["name"]} ({mid})')
    for mid, (name, source) in HAND_ADDED.items():
        if mid in SIGNED or mid in RETIRED or mid in REMOVED:
            continue                    # a later decision wins: he signed, retired or was taken out after the hand add
        if mid not in idx:
            sys.exit(f'HAND_ADDED {name} ({mid}) has no 2026 MLB row; nothing written.')
        if mid not in players:
            players[mid] = {'mlbId': mid, 'name': idx[mid]['name'], 'sources': [source]}
            print(f'added {idx[mid]["name"]} ({mid}, {source})')
    for mid, name in limbo_for_mlb_list(idx):
        if mid not in players:
            players[mid] = {'mlbId': mid, 'name': idx[mid]['name'], 'sources': [LIMBO_SOURCE]}
            print(f'added {idx[mid]["name"]} ({mid}, {LIMBO_SOURCE})')
    no_birth = write_out(players)
    print(f'Wrote {len(players)} players (was {n0}), {no_birth} without a birth date')


def resolve_on_list(token, players):
    """An MLB id or a name -> the list entry. The name is matched against the LIST (its entries carry the id), never against the
    leaderboard. No match or more than one match stops the run."""
    if token.isdigit():
        e = players.get(int(token))
        if not e:
            sys.exit(f'--remove {token}: no player with that id is on the list. Nothing written.')
        return e
    want = norm_name(token)
    hits = [e for e in players.values() if norm_name(' '.join(reversed(e['name'].split(', ', 1)))) == want or norm_name(e['name']) == want]
    if len(hits) != 1:
        near = sorted(e['name'] for e in players.values() if want.split()[-1] in norm_name(e['name']))[:8] if want else []
        sys.exit(f'--remove "{token}": {len(hits)} players on the list match that name. Nothing written.'
                 + (f' Close names: {near}. Use the MLB id.' if near else ' Use the MLB id.'))
    return hits[0]


def remove_players(tokens, note, push):
    """Add players to REMOVED in this source file, rebuild the JSON, drop them from the AAA list, and with push commit and push the files."""
    with open(OUT) as f:
        players = {e['mlbId']: e for e in json.load(f)['players']}
    # The AAA Free Agents tabs (data/aaa_free_agents.json, build_aaa_free_agents.py) hold players who are not on the MLB list;
    # a removal covers both files, so one command takes a player off every Free Agents tab.
    aaa = None
    if os.path.exists(AAA_OUT):
        with open(AAA_OUT) as f:
            aaa = json.load(f)
        for r in aaa['pitchers'] + aaa['hitters']:
            players.setdefault(r['mlbId'], {'mlbId': r['mlbId'], 'name': r.get('pitcher') or r.get('hitter')})
    picked = []
    for t in tokens:
        e = resolve_on_list(t.strip(), players)
        if e['mlbId'] not in [p['mlbId'] for p in picked]:
            picked.append(e)
    src_path = os.path.abspath(__file__)
    with open(src_path, encoding='utf-8') as f:
        src = f.read()
    start = src.index('\nREMOVED = {\n')
    end = src.index('\n}\n', start)                 # the closing brace of the REMOVED block
    why = f'per Wally {date.today().isoformat()}' + (f' ({note})' if note else '')
    lines = ''
    for e in picked:
        last, first = (e['name'].split(', ', 1) + [''])[:2]
        label = f'{first} {last}'.strip() + ', ' + why
        lines += f'\n    {e["mlbId"]}: {label!r},'
        REMOVED[e['mlbId']] = label
    new_src = src[:end] + lines + src[end:]
    import ast
    ast.parse(new_src)                               # never write a file that does not parse
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(src_path), suffix='.py')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(new_src)
    os.replace(tmp_path, src_path)
    overrides_only()
    gone = {e['mlbId'] for e in picked}
    if aaa is not None:
        n0 = len(aaa['pitchers']) + len(aaa['hitters'])
        for k in ('pitchers', 'hitters'):
            aaa[k] = [r for r in aaa[k] if r['mlbId'] not in gone]
        fd, tmp_aaa = tempfile.mkstemp(dir=DATA, suffix='.json')
        with os.fdopen(fd, 'w') as f:
            json.dump(aaa, f, separators=(',', ':'), ensure_ascii=False)
        os.replace(tmp_aaa, AAA_OUT)
        print(f'AAA list: {n0 - len(aaa["pitchers"]) - len(aaa["hitters"])} rows removed, {len(aaa["pitchers"])} pitchers and {len(aaa["hitters"])} hitters left')
    for e in picked:
        if e['mlbId'] in ROLE_SP:
            print(f'NOTE: {e["name"]} is in ROLE_SP, so his hpWAR stays a starter\'s. To end that, delete him from ROLE_SP, '
                  f'then run scripts/builders/build_hpwar.py and the workflow.')
    names = ', '.join(e['name'] for e in picked)
    rel = [os.path.relpath(src_path, ROOT), os.path.relpath(OUT, ROOT)] + ([os.path.relpath(AAA_OUT, ROOT)] if aaa is not None else [])
    msg = f'Free agents: remove {names} per Wally'
    if not push:
        print('Not pushed. To publish:\n    git commit -m ' + repr(msg) + ' -- ' + ' '.join(rel) + '\n    git push')
        return
    # A push while an update-leaderboard run is in flight can make that run fail at its commit step (CLAUDE.md).
    runs = subprocess.run(['gh', 'run', 'list', '--workflow', 'update-leaderboard.yml', '-L', '3', '--json', 'status', '-q', '.[].status'],
                          capture_output=True, text=True)
    if runs.returncode != 0:
        sys.exit(f'Files written, NOT pushed: could not read the workflow state ({runs.stderr.strip()}). Commit and push by hand when no run is in flight.')
    if any(st in ('queued', 'in_progress', 'waiting', 'requested', 'pending') for st in runs.stdout.split()):
        sys.exit('Files written, NOT pushed: an update-leaderboard run is in flight. Commit and push when it is green:\n'
                 '    git commit -m ' + repr(msg) + ' -- ' + ' '.join(rel) + '\n    git push')
    for cmd in (['git', 'commit', '-q', '-m', msg, '--'] + rel, ['git', 'push', '-q']):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f'{" ".join(cmd[:2])} failed, the change is NOT live: {(r.stderr or r.stdout).strip()}')
    print(f'Committed and pushed. Live now: {names} off the free-agent list.')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # The tracker for the class being built, by year: Downloads also holds past trackers
    # (the contract model's history), and the newest file is not always this class.
    ap.add_argument('--fangraphs', default=newest(f'{BASE_SEASON + 1}-free-agent-tracker*.xlsx'))
    ap.add_argument('--released', default=os.path.join(DOWNLOADS, 'released.numbers'))
    ap.add_argument('--elected', default=os.path.join(DOWNLOADS, 'elected fa.numbers'))
    ap.add_argument('--overrides-only', action='store_true',
                    help='apply SIGNED, RETIRED, REMOVED, MLBPA_XXB and HAND_ADDED to the current JSON and stop; reads no source list')
    ap.add_argument('--remove', nargs='+', metavar='NAME_OR_ID',
                    help='take these players off the list: adds them to REMOVED in this file and rebuilds the JSON; reads no source list')
    ap.add_argument('--note', default='', help='with --remove: a short reason kept beside the name in REMOVED')
    ap.add_argument('--push', action='store_true', help='with --remove: commit the two files and push (refused while a site run is in flight)')
    args = ap.parse_args()
    if args.remove:
        remove_players(args.remove, args.note, args.push)
        return
    if args.overrides_only:
        overrides_only()
        return
    for label, p in (('FanGraphs tracker', args.fangraphs), ('released', args.released),
                     ('elected FA', args.elected)):
        if not p or not os.path.exists(p):
            sys.exit(f'{label} file not found: {p}')

    idx, _by_name = mlb_index()
    players = {}   # mlbId -> entry
    dropped = []   # (source, name, reason)

    def add(mid, source, status=None):
        if mid in SIGNED or mid in RETIRED or mid in REMOVED:
            return
        e = players.setdefault(mid, {'mlbId': mid, 'name': idx[mid]['name'], 'sources': []})
        if source not in e['sources']:
            e['sources'].append(source)
        if status:
            e['fgStatus'] = status

    fg = read_fangraphs(args.fangraphs)
    fg_ids = fangraphs_ids(BASE_SEASON)
    n_fg_excl = 0
    for r in fg:
        if r['status'] in FG_EXCLUDE:
            n_fg_excl += 1
            continue
        mid = fg_ids.get(r['fgId'])
        if mid is None or mid not in idx:
            dropped.append(('fangraphs', r['name'], 'no 2026 MLB row'))
        else:
            add(mid, 'fangraphs', r['status'])

    with tempfile.TemporaryDirectory() as tmp:
        lists = (('released', read_numbers(args.released, tmp)),
                 ('elected', read_numbers(args.elected, tmp)))
    bad_dates = [r for _s, rows in lists for r in rows
                 if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', r['date'] or '')]
    if bad_dates:
        sys.exit(f"{len(bad_dates)} transaction row(s) have no yyyy-mm-dd Date "
                 f"(first: {bad_dates[0]['name']!r} {bad_dates[0]['date']!r}); the id lookup needs it.")
    tx_ids = transaction_ids({r['date'] for _s, rows in lists for r in rows})
    for source, rows in lists:
        for r in rows:
            mid, why = resolve_transaction(r, tx_ids, idx)
            if mid is None:
                dropped.append((source, r['name'], why))
            else:
                add(mid, source)

    for mid in MLBPA_XXB:
        if mid not in idx:
            sys.exit(f'MLBPA_XXB {MLBPA_XXB[mid]} ({mid}) has no 2026 MLB row; nothing written.')
        add(mid, 'mlbpa')
    for mid, (name, source) in HAND_ADDED.items():
        if mid not in idx:
            sys.exit(f'HAND_ADDED {name} ({mid}) has no 2026 MLB row; nothing written.')
        add(mid, source)
    for mid, name in limbo_for_mlb_list(idx):
        add(mid, LIMBO_SOURCE)
    no_birth = write_out(players)

    print(f'FanGraphs: {len(fg)} rows, {n_fg_excl} excluded as NOT_HAPPENING / PROBABLY_NOT_FA')
    for source, rows in lists:
        print(f'{source}: {len(rows)} rows')
    by_src = {}
    for e in players.values():
        by_src[' + '.join(e['sources'])] = by_src.get(' + '.join(e['sources']), 0) + 1
    for k, v in sorted(by_src.items()):
        print(f'  {v:4d}  {k}')
    print(f'Left out as already signed (SIGNED): {len(SIGNED)}')
    print(f'Wrote {len(players)} players to {os.path.relpath(OUT, ROOT)} ({no_birth} without a birth date, age blank)')
    amb = [d for d in dropped if d[2].startswith('ambiguous')]
    notx = [d for d in dropped if d[2] == 'no transaction on that date']
    nomlb = [d for d in dropped if d[2] == 'no 2026 MLB row']
    print(f'Left out: {len(nomlb)} with no 2026 MLB row, {len(notx)} with no transaction '
          f'on their date, {len(amb)} ambiguous')
    for s, n, why in amb:
        print(f'  AMBIGUOUS  {s:9s} {n}  ({why})')
    for s, n, why in notx:
        print(f'  NO TRANSACTION FOUND  {s:9s} {n}')
    if os.environ.get('FA_VERBOSE'):
        for s, n, why in nomlb:
            print(f'  no MLB row {s:9s} {n}')


if __name__ == '__main__':
    main()
