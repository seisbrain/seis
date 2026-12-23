### Fixed

- The bool column `preferred` of an origins, magnitudes or focal mechanisms table counts: the row that is True becomes its event's preferred one, unless an events table given with it names another. It was ignored, and programs read the last origin. More than one True an event is a `ValueError`, and so is text in the column.
