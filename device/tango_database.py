"""pytango's Tango database (pydb, on SQLite), without its messages to Starters.

On each export of a device server, pydb tells the Starter of the server's host (tango/admin/HOST) to
update its list. There is no Starter here, and to find out it asks the database, which is itself, busy
with the export: at a database other hosts can reach, each export then holds the database for 6 s, and
the devices that start meanwhile fail. The arguments are those of tango.databaseds.database.
"""
import sys

from tango.databaseds import database
from tango.databaseds.db_access import sqlite3


def get_db(personal_name="2"):
    return sqlite3.Sqlite3Database(personal_name, fire_to_starter=False)


sqlite3.get_db = get_db
database.main(sys.argv[1:])
