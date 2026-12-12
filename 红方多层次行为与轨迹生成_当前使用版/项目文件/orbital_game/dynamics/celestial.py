"""Geocentric inertial J2, Sun/Moon gravity and cannonball solar pressure.

Ephemerides must be explicitly supplied in metres/seconds in an equatorial,
nonrotating geocentric frame aligned with the simulation's ECI axes. No real
astronomical ephemeris is invented and no out-of-range extrapolation is done.
The circular chief is a kinematic reference, not a perturbed physical vehicle.
"""
import numpy as np

AU_M=149597870700.


class TableEphemeris:
    """Cubic Hermite interpolation of supplied positions and velocities."""
    def __init__(self,table):
        if table.get("frame")!="ECI_equatorial":raise ValueError("ephemeris frame must be ECI_equatorial")
        if not table.get("source") or not table.get("time_origin"):raise ValueError("ephemeris source and time_origin required")
        self.times=np.asarray(table["times_s"],dtype=float)
        if self.times.ndim!=1 or len(self.times)<2 or not np.all(np.isfinite(self.times)) or np.any(np.diff(self.times)<=0):
            raise ValueError("ephemeris times must be finite and strictly increasing")
        self.bodies={}
        for name in ("sun","moon"):
            body=table[name];states=np.asarray(body["states_eci"],dtype=float);mu=float(body["mu_m3_s2"])
            if states.shape!=(len(self.times),6) or not np.all(np.isfinite(states)) or not np.isfinite(mu) or mu<=0:
                raise ValueError("invalid body states or gravitational parameter")
            self.bodies[name]=(states,mu)

    def state(self,name,time_s):
        t=float(time_s)
        if not np.isfinite(t) or t<self.times[0]-1e-9 or t>self.times[-1]+1e-9:
            raise ValueError("ephemeris does not cover requested absolute simulation time")
        t=float(np.clip(t,self.times[0],self.times[-1]));i=min(len(self.times)-2,max(0,int(np.searchsorted(self.times,t)-1)))
        h=self.times[i+1]-self.times[i];s=(t-self.times[i])/h
        states,_=self.bodies[name];p0,v0=states[i,:3],states[i,3:];p1,v1=states[i+1,:3],states[i+1,3:]
        p=(2*s**3-3*s*s+1)*p0+(s**3-2*s*s+s)*h*v0+(-2*s**3+3*s*s)*p1+(s**3-s*s)*h*v1
        v=((6*s*s-6*s)*p0+(-6*s*s+6*s)*p1)/h+(3*s*s-4*s+1)*v0+(3*s*s-2*s)*v1
        return np.r_[p,v]


def third_body_acceleration(position,body_position,mu):
    r=np.asarray(position,dtype=float);s=np.asarray(body_position,dtype=float);d=s-r
    ns=np.linalg.norm(s);nd=np.linalg.norm(d)
    if min(ns,nd)<=0:raise ValueError("singular third body geometry")
    # The indirect term removes Earth's acceleration, not the chief's.
    return float(mu)*(d/nd**3-s/ns**3)


def j2_acceleration_eci(position,mu,j2,earth_radius):
    r=np.asarray(position,dtype=float);norm=np.linalg.norm(r)
    if norm<=0:raise ValueError("singular geocentric position")
    z2=(r[2]/norm)**2
    return 1.5*j2*mu*earth_radius**2/norm**5*r*np.array([5*z2-1,5*z2-1,5*z2-3])


def sunlight_fraction(position,sun_position,earth_radius,sun_radius):
    """Visible solar disc fraction from apparent circular-disc overlap."""
    r=np.asarray(position);to_sun=np.asarray(sun_position)-r
    distance=np.linalg.norm(to_sun);rn=np.linalg.norm(r)
    if rn<=earth_radius or distance<=sun_radius:raise ValueError("observer inside occulting/radiating body")
    a=float(np.arcsin(sun_radius/distance));b=float(np.arcsin(earth_radius/rn))
    c=float(np.arccos(np.clip(np.dot(-r,to_sun)/(rn*distance),-1.,1.)))
    if c>=a+b:return 1.
    if c<=abs(b-a):return float(max(0.,1.-min(a,b)**2/a**2))
    ca=np.clip((c*c+a*a-b*b)/(2*c*a),-1.,1.);cb=np.clip((c*c+b*b-a*a)/(2*c*b),-1.,1.)
    overlap=a*a*np.arccos(ca)+b*b*np.arccos(cb)-.5*np.sqrt(max(0.,(-c+a+b)*(c+a-b)*(c-a+b)*(c+a+b)))
    return float(np.clip(1.-overlap/(np.pi*a*a),0.,1.))


def acceleration_components(position,time_s,config,mu,ephemeris=None):
    eph=ephemeris or TableEphemeris(config.ephemeris)
    r=np.asarray(position,dtype=float);result={}
    result["j2"]=j2_acceleration_eci(r,mu,config.j2,config.earth_radius_m)*config.j2_scale
    for name in ("sun","moon"):
        body=eph.state(name,time_s)[:3]
        result[name+"_gravity"]=third_body_acceleration(r,body,eph.bodies[name][1])
    sun=eph.state("sun",time_s)[:3];away=r-sun;distance=np.linalg.norm(away)
    light=sunlight_fraction(r,sun,config.earth_radius_m,config.sun_radius_m)
    result["solar_pressure"]=config.solar_pressure_n_m2*config.srp_cr*config.srp_area_mass_m2_kg*(AU_M/distance)**2*light*away/distance
    return result


def integrate_eci(position,velocity,*,start_time_s,dt,mu,config):
    eph=TableEphemeris(config.ephemeris)
    # Validate the whole interval before changing a state.
    eph.state("sun",start_time_s);eph.state("sun",start_time_s+dt)
    subdivisions=max(1,int(np.ceil(dt/config.integration_step_s)));h=dt/subdivisions
    y=np.r_[position,velocity].astype(float)
    def derivative(t,state):
        r=state[:3];acc=-mu*r/np.linalg.norm(r)**3
        acc+=sum(acceleration_components(r,t,config,mu,eph).values(),start=np.zeros(3))
        return np.r_[state[3:],acc]
    for k in range(subdivisions):
        t=start_time_s+k*h;k1=derivative(t,y);k2=derivative(t+h/2,y+h*k1/2)
        k3=derivative(t+h/2,y+h*k2/2);k4=derivative(t+h,y+h*k3)
        y+=h*(k1+2*k2+2*k3+k4)/6
    return y[:3],y[3:]
