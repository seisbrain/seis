c nx0 = maximum source-station distance bins for look-up tables
c nd0 = maximum source depth bins for look-up tables
c nindex = maximum number of velocity model look-up tables
c dep1,dep2,dep3 = minimum source depth, maximum, and interval
c del1,del2,del3 = minimum source-station distance, maximum, and interval
c pmin = minimum ray parameter for ray tracing
c nump = number of rays traced
c aseis: tables extended from 0-39 km depth (3 km step) and 0-200 km
c distance to 0-100 km depth and 0-300 km distance (2 km steps)
      parameter(nx0=151,nd0=51,nindex=10)
      parameter(dep1=0,dep2=100,dep3=2)
      parameter(del1=0,del2=300,del3=2)
      parameter(pmin=0,nump=9000)
