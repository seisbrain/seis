c aseis_driver.f -- HASH driver written for aseis (not part of HASH v1.2).
c
c It replaces the station/phase-file readers of the HASH sample drivers
c with a simple free-format exchange file that the aseis Python package
c writes, and it writes a free-format result file that aseis parses.
c All focal mechanism work is done by the unmodified HASH subroutines
c (FOCALMC, FOCALAMP_MC, MECH_PROB, GET_MISF, GET_MISF_AMP, GET_GAP,
c MK_TABLE, GET_TTS).
c
c Control input (standard input, list-directed):
c   line 1: input file name
c   line 2: output file name
c   line 3: npolmin max_agap max_pgap dang nmc maxout badfrac delmax
c           cangle prob_max
c   line 4: use_amp qbadfac
c           use_amp = 0 -> polarities only (FOCALMC, as hash_driver2)
c           use_amp = 1 -> polarities and S/P ratios (FOCALAMP_MC, as
c                          hash_driver3)
c   line 5: takeoff mode
c           0 -> azimuth and takeoff angle (with uncertainties) are given
c                for each observation (as hash_driver1)
c           1 -> takeoff angles are computed from 1D velocity models and
c                the source depth is perturbed by its uncertainty (as
c                hash_driver2). Then line 6 gives the number of models
c                and the following lines give one model file each, as
c                read by MK_TABLE.
c
c Input file (list-directed, one record per line), for each event:
c   ievent nobs qlat qlon qdep seh sez
c   then nobs lines of
c   azi the sazi sthe dist pol qual spr
c     azi, the   : azimuth and takeoff angle (deg); the is ignored in
c                  takeoff mode 1
c     sazi, sthe : 1-sigma uncertainty of azi and the (deg, mode 0 only)
c     dist       : source-station distance (km)
c     pol        : +1 (up), -1 (down), 0 for an S/P ratio observation
c     qual       : 0 impulsive, 1 emergent
c     spr        : log10(S/P amplitude ratio), used when pol = 0
c
c Output file, for each event:
c   OBS ievent iobs azi the        (first-trial angles of each used obs)
c   (npolmin counts polarities, or polarities plus S/P ratios when
c   use_amp = 1)
c   MECH ievent imult nmult strike dip rake var1 var2 nppl nspr mfrac
c        mavg stdr prob magap mpgap nacc qual
c   PLANE ievent strike dip rake   (up to maxout acceptable planes)
c Observations that are dropped (bad polarity code, beyond delmax,
c emergent S/P-mode polarities) get no OBS line.

      include 'param.inc'
      include 'rot.inc'
      include 'vel.inc'

      integer ievent,nobs,iobs(npick0)
      real qlat,qlon,qdep,seh,sez
      real azi,the,sazi,sthe,dist,spr
      integer ipol,iqual
      integer p_pol(npick0),p_qual(npick0)
      real sp_ratio(npick0)
      real p_azi_mc(npick0,nmc0),p_the_mc(npick0,nmc0)
      integer index(nmc0)
      real qdep2(nmc0)
      integer nmc,npol,nppl,nspr

      integer nout1,nout2,nmult,nf2
      real str_avg(5),dip_avg(5),rak_avg(5)
      real f1norm(3,nmax0),f2norm(3,nmax0)
      real strike2(nmax0),dip2(nmax0),rake2(nmax0)
      real var_est(2,5),var_avg(5)
      real mfrac(5),stdr(5),mavg(5),prob(5)
      character*1 qual(5)

      integer npolmin,max_agap,max_pgap,magap,mpgap,maxout,maxsub
      integer use_amp,itmode,ntab,nmismax,nextra,iflag,ibad,nused
      real dang,dang2,badfrac,delmax,cangle,prob_max,qbadfac
      real qmismax,qextra,dmin,dmax,val
      character*256 infile,outfile

      read (*,'(a)') infile
      read (*,'(a)') outfile
      read *,npolmin,max_agap,max_pgap,dang,nmc,maxout,badfrac,
     &       delmax,cangle,prob_max
      read *,use_amp,qbadfac
      read *,itmode

      if (nmc.lt.1.or.nmc.gt.nmc0) then
        print *,'ASEIS ERROR: number of trials must be 1 to ',nmc0
        call exit(2)
      end if
      if (maxout.lt.0) maxout=0
      if (maxout.gt.nmax0) maxout=nmax0
      dang2=max(dang0,dang)

c depth range covered by the takeoff angle tables
      dmin=dep1
      dmax=dep1+dep3*real(int((dep2+dep3/20.-dep1)/dep3))
      ntab=0
      if (itmode.eq.1) then
        call MK_TABLE(ntab)
        if (ntab.lt.1.or.ntab.gt.nindex) then
          print *,'ASEIS ERROR: velocity model count must be 1 to ',
     &            nindex
          call exit(2)
        end if
      end if

      open (12,file=infile,status='old')
      open (13,file=outfile)

20    continue
      read (12,*,end=999) ievent,nobs,qlat,qlon,qdep,seh,sez
      if (sez.le.0.) sez=1.

c source depth and velocity model for each trial (takeoff mode 1)
      qdep2(1)=qdep
      index(1)=1
      do nm=2,nmc
        call RAN_NORM(val)
        qdep2(nm)=qdep+sez*val
        if (ntab.gt.0) index(nm)=mod(nm,ntab)+1
      end do
      do nm=1,nmc
        qdep2(nm)=max(dmin,min(dmax,qdep2(nm)))
      end do

      k=0
      nppl=0
      nspr=0
      do 100 i=1,nobs
        read (12,*) azi,the,sazi,sthe,dist,ipol,iqual,spr
        if (k.ge.npick0) goto 100
        if (dist.gt.delmax) goto 100
        if (ipol.ne.1.and.ipol.ne.-1.and.ipol.ne.0) goto 100
        if (ipol.eq.0.and.use_amp.ne.1) goto 100
c the amplitude-ratio driver only uses impulsive polarities
        if (use_amp.eq.1.and.ipol.ne.0.and.iqual.ne.0) goto 100
        k=k+1
        iobs(k)=i
        p_pol(k)=ipol
        p_qual(k)=iqual
        if (ipol.eq.0) then
          sp_ratio(k)=spr
          nspr=nspr+1
        else
          sp_ratio(k)=0.
          nppl=nppl+1
        end if
        p_azi_mc(k,1)=azi
        if (itmode.eq.1) then
          ibad=0
          do nm=1,nmc
            p_azi_mc(k,nm)=azi
            call GET_TTS(index(nm),dist,qdep2(nm),p_the_mc(k,nm),iflag)
            if (iflag.eq.-1.or.p_the_mc(k,nm).ge.999.) ibad=1
          end do
          if (ibad.eq.1) then
c no takeoff angle for this geometry: drop the observation
            k=k-1
            if (ipol.eq.0) then
              nspr=nspr-1
            else
              nppl=nppl-1
            end if
            goto 100
          end if
        else
          p_the_mc(k,1)=the
          do nm=2,nmc
            call RAN_NORM(val)
            p_azi_mc(k,nm)=azi+sazi*val
            call RAN_NORM(val)
            p_the_mc(k,nm)=the+sthe*val
          end do
        end if
100   continue
      npol=k

      do k=1,npol
        write (13,'(a,1x,i8,1x,i6,2(1x,f8.3))') 'OBS',ievent,iobs(k),
     &        p_azi_mc(k,1),p_the_mc(k,1)
      end do

      nmult=1
      nout1=0
      nout2=0
      magap=0
      mpgap=0
      mavg(1)=0.
      stdr(1)=0.

      nused=nppl
      if (use_amp.eq.1) nused=nppl+nspr
      if (nused.lt.npolmin) then
        call SET_FAIL(str_avg,dip_avg,rak_avg,var_est,mfrac,qual,prob,
     &                'F')
        goto 400
      end if

      call GET_GAP(npol,p_azi_mc,p_the_mc,magap,mpgap)
      if ((magap.gt.max_agap).or.(mpgap.gt.max_pgap)) then
        call SET_FAIL(str_avg,dip_avg,rak_avg,var_est,mfrac,qual,prob,
     &                'E')
        goto 400
      end if

      maxsub=nmax0
      nmismax=max(nint(nppl*badfrac),2)
      nextra=max(nint(nppl*badfrac*0.5),2)
      if (use_amp.eq.1) then
        qmismax=max(nspr*qbadfac,2.0)
        qextra=max(nspr*qbadfac*0.5,2.0)
        call FOCALAMP_MC(p_azi_mc,p_the_mc,sp_ratio,p_pol,npol,nmc,
     &      dang2,maxsub,nextra,nmismax,qextra,qmismax,nf2,strike2,
     &      dip2,rake2,f1norm,f2norm)
      else
        call FOCALMC(p_azi_mc,p_the_mc,p_pol,p_qual,npol,nmc,
     &      dang2,maxsub,nextra,nmismax,nf2,strike2,dip2,
     &      rake2,f1norm,f2norm)
      end if
      nout2=min(nmax0,nf2)
      nout1=min(maxout,nf2)

      if (nout2.lt.1) then
        call SET_FAIL(str_avg,dip_avg,rak_avg,var_est,mfrac,qual,prob,
     &                'F')
        goto 400
      end if

c MECH_PROB overwrites its count argument: pass a copy so nout2 still
c reports the number of acceptable planes
      nprob=nout2
      call MECH_PROB(nprob,f1norm,f2norm,cangle,prob_max,nmult,
     &      str_avg,dip_avg,rak_avg,prob,var_est)

      do 390 imult=1,nmult
        var_avg(imult)=(var_est(1,imult)+var_est(2,imult))/2.
        if (use_amp.eq.1) then
          call GET_MISF_AMP(npol,p_azi_mc,p_the_mc,sp_ratio,p_pol,
     &        str_avg(imult),dip_avg(imult),rak_avg(imult),
     &        mfrac(imult),mavg(imult),stdr(imult))
c quality rating of hash_driver3
          if ((prob(imult).gt.0.8).and.(var_avg(imult).le.25)) then
            qual(imult)='A'
          else if ((prob(imult).gt.0.6).and.
     &             (var_avg(imult).le.35)) then
            qual(imult)='B'
          else if ((prob(imult).gt.0.5).and.
     &             (var_avg(imult).le.45)) then
            qual(imult)='C'
          else
            qual(imult)='D'
          end if
        else
          call GET_MISF(npol,p_azi_mc,p_the_mc,p_pol,p_qual,
     &        str_avg(imult),dip_avg(imult),rak_avg(imult),
     &        mfrac(imult),stdr(imult))
          mavg(imult)=0.
c quality rating of hash_driver2
          if ((prob(imult).gt.0.8).and.(var_avg(imult).le.25).and.
     &        (mfrac(imult).le.0.15).and.(stdr(imult).ge.0.5)) then
            qual(imult)='A'
          else if ((prob(imult).gt.0.6).and.(var_avg(imult).le.35)
     &        .and.(mfrac(imult).le.0.2).and.(stdr(imult).ge.0.4)) then
            qual(imult)='B'
          else if ((prob(imult).gt.0.5).and.(var_avg(imult).le.45)
     &        .and.(mfrac(imult).le.0.3).and.(stdr(imult).ge.0.3)) then
            qual(imult)='C'
          else
            qual(imult)='D'
          end if
        end if
390   continue

400   continue
      do i=1,nmult
        write (13,410) 'MECH',ievent,i,nmult,str_avg(i),dip_avg(i),
     &    rak_avg(i),var_est(1,i),var_est(2,i),nppl,nspr,mfrac(i),
     &    mavg(i),stdr(i),prob(i),magap,mpgap,nout2,qual(i)
      end do
410   format (a,1x,i8,1x,i2,1x,i2,3(1x,f8.2),2(1x,f7.2),2(1x,i5),
     &        4(1x,f8.4),3(1x,i5),1x,a1)
      do ic=1,nout1
        write (13,420) 'PLANE',ievent,strike2(ic),dip2(ic),rake2(ic)
      end do
420   format (a,1x,i8,3(1x,f8.2))
      goto 20

999   close (12)
      close (13)
      stop
      end

c ------------------------------------------------------------ c
c fill the solution arrays for an event without a mechanism

      subroutine SET_FAIL(str_avg,dip_avg,rak_avg,var_est,mfrac,qual,
     &                    prob,flag)
      real str_avg(5),dip_avg(5),rak_avg(5),var_est(2,5),mfrac(5)
      real prob(5)
      character*1 qual(5),flag
      str_avg(1)=999
      dip_avg(1)=99
      rak_avg(1)=999
      var_est(1,1)=99
      var_est(2,1)=99
      mfrac(1)=0.99
      qual(1)=flag
      prob(1)=0.0
      return
      end
