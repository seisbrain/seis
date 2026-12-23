/* The clock that VELEST calls to print the time of a run: always 0. */
long clock_(void) { return 0; }
long time_(void) { return 0; }
void ctime_(char *text, long length) { (void)text; (void)length; }
int sprintf_(void) { return 0; }
