
##############################################################################################################
## Environment classes
##
## B = batch size; N = number of units of the corresponding type.
## Per-unit fields: (B, N), including N = 1 for single units.
## Positions: (B, N, 2), with coordinates (x, y).
## Game-level fields: (B, 1).
##############################################################################################################

##############################################################################################################
## Imports
#

import jax
import jax.numpy as jnp
from typing import NamedTuple

##############################################################################################################
## Ships
#

class Type_23_Frigate(NamedTuple):

    active: jnp.ndarray # (B, N_fr): whether the frigate is active
    position: jnp.ndarray # (B, N_fr, 2): continuous board coordinates (x, y), including half-square positions
    grid_position: jnp.ndarray # (B, N_fr, 2): rounded integer board-square coordinates (x, y)
    course: jnp.ndarray # (B, N_fr, 2): current course (dx, dy), with components in {-1, 0, 1}
    speed: jnp.ndarray # (B, N_fr): current speed in squares per turn

    health: jnp.ndarray # (B, N_fr): remaining health points

    lfas_ready: jnp.ndarray # (B, N_fr): whether current speed is 0.5 squares per turn, allowing LFAS activation
    lfas_on: jnp.ndarray # (B, N_fr): whether LFAS is currently on; activation requires it to be off
    lfas_contacts: jnp.ndarray # (B, N_fr, N_red_units, 2): contact positions (x, y) in randomly assigned slots to conceal unit identity; (-1, -1) indicates an unused slot

    mtls_turn_ammo: jnp.ndarray # (B, N_fr): MTLS shots remaining this turn; reset to 2 at turn start
    mtls_hit_rolls: jnp.ndarray # (B, N_fr, 2): hit-roll results per frigate shot, in firing order; False for misses or unused slots
    
##

class Wave_Class_RFA(NamedTuple):

    active: jnp.ndarray # (B, N_wa): whether the Wave Class is active
    position: jnp.ndarray # (B, N_wa, 2): continuous board coordinates (x, y), including half-square positions
    grid_position: jnp.ndarray # (B, N_wa, 2): rounded integer board-square coordinates (x, y)
    course: jnp.ndarray # (B, N_wa, 2): current course (dx, dy), with components in {-1, 0, 1}
    speed: jnp.ndarray # (B, N_wa): current speed in squares per turn

    health: jnp.ndarray # (B, N_wa): remaining health points

##

class Merchant_Vessel(NamedTuple):

    active: jnp.ndarray # (B, N_mv): whether the merchant vessel is active
    position: jnp.ndarray # (B, N_mv, 2): continuous board coordinates (x, y)
    grid_position: jnp.ndarray # (B, N_mv, 2): rounded integer board-square coordinates (x, y)
    course: jnp.ndarray # (B, N_mv, 2): fixed southward course (0, -1)
    speed: jnp.ndarray # (B, N_mv): fixed speed of 1 square per turn

    health: jnp.ndarray # (B, N_mv): remaining health points

##############################################################################################################
## Aircraft
#

class Merlin_Mk2(NamedTuple):

    active: jnp.ndarray # (B, N_me): whether the aircraft is active
    grid_position: jnp.ndarray # (B, N_me, 2): integer board-square coordinates (x, y)
    turn_budget: jnp.ndarray # (B, N_me): remaining movement-budget steps; initially 7; move/loiter costs 1, dip costs 3
    dips_this_turn: jnp.ndarray # (B, N_me): completed dips this turn, including unsuccessful searches; reset to 0 at round-end
    
    endurance: jnp.ndarray # (B, N_me): remaining flight time in minutes; expending a torpedo does not increase it

    on_deck: jnp.ndarray # (B, N_me): whether the aircraft is on a ship's deck
    running_status: jnp.ndarray # (B, N_me): whether the aircraft's engines are running
    host_ship: jnp.ndarray # (B, N_me): current host index, frigates first then Wave Class RFAs; N_fr + N_wa means airborne
    afbf_time_left: jnp.ndarray # (B, N_me): minutes remaining in AF/BF servicing; 0 means no servicing in progress
    deck_alert_time_left: jnp.ndarray # (B, N_me): minutes of deck alert remaining before AF/BF servicing is required
    resupply_time_left: jnp.ndarray # (B, N_me): minutes remaining in refuelling and rearming; 0 means no resupply in progress
    etbol: jnp.ndarray # (B, N_me): minutes until available following a failed launch; 0 means no failed-launch delay
    has_flown: jnp.ndarray # (B, N): whether ever launched successfully    

    remaining_stingrays: jnp.ndarray # (B, N_me): remaining Stingray torpedoes
    stingrays_fired_this_turn: jnp.ndarray # (B, N): torpedoes fired this round
    stingray_hit_rolls: jnp.ndarray # (B, N_me, N_me_ammo): hit-roll results per Merlin torpedo, in firing order; False for misses or unused slots
    
    launched_this_turn: jnp.ndarray # (B, N_me): whether launch was attempted this turn; reset at turn start
    recovered_this_turn: jnp.ndarray # (B, N_me): whether recovery occurred this turn; reset at turn start

    dip_contacts: jnp.ndarray # (B, N_me, 2, N_red_units, 2): contact positions per Merlin and dip, in randomly assigned slots; (-1, -1) indicates an unused slot
    dip_classification: jnp.ndarray # (B, N_me, 2, N_red_units): classification aligned with dip_contacts; 0 = possub, 1 = Sub, 2 = NonSub; -1 indicates an unused slot

##

class Wildcat(NamedTuple):

    active: jnp.ndarray # (B, N_wi): whether the aircraft is active
    grid_position: jnp.ndarray # (B, N_wi, 2): integer board-square coordinates (x, y)
    turn_budget: jnp.ndarray # (B, N_wi): remaining movement-budget steps; initially 7; move/loiter costs 1

    endurance: jnp.ndarray # (B, N_wi): remaining flight time in minutes; expending a torpedo does not increase it

    on_deck: jnp.ndarray # (B, N_wi): whether the aircraft is on a ship's deck
    running_status: jnp.ndarray # (B, N_wi): whether the aircraft's engines are running
    host_ship: jnp.ndarray # (B, N_wi): current host index using frigates-first ship ordering; only frigates are eligible; N_fr + N_wa means airborne
    afbf_time_left: jnp.ndarray # (B, N_wi): minutes remaining in AF/BF servicing; 0 means no servicing in progress
    deck_alert_time_left: jnp.ndarray # (B, N_wi): minutes of deck alert remaining before AF/BF servicing is required
    resupply_time_left: jnp.ndarray # (B, N_wi): minutes remaining in refuelling and rearming; 0 means no resupply in progress
    etbol: jnp.ndarray # (B, N_wi): minutes until available following a failed launch; 0 means no failed-launch delay
    has_flown: jnp.ndarray # (B, N): whether ever launched successfully
    
    remaining_stingrays: jnp.ndarray # (B, N_wi): remaining Stingray torpedoes
    stingrays_fired_this_turn: jnp.ndarray # (B, N): torpedoes fired this round
    stingray_hit_rolls: jnp.ndarray # (B, N_wi, N_wi_ammo): hit-roll results per Wildcat torpedo, in firing order; False for misses or unused slots

    launched_this_turn: jnp.ndarray # (B, N_wi): whether launch was attempted this turn; reset at turn start
    recovered_this_turn: jnp.ndarray # (B, N_wi): whether recovery occurred this turn; reset at turn start

##############################################################################################################
## Searcher class
#

class Searcher(NamedTuple):
    """BLUE units and everything BLUE knows."""

    ## Units
    type_23_frigates: Type_23_Frigate # Batched frigate states and LFAS contacts
    wave_class_rfas: Wave_Class_RFA # Batched Wave Class states
    merchant_vessels: Merchant_Vessel # Batched merchant vessel states
    merlin_mk2s: Merlin_Mk2 # Batched Merlin states and dipping-sonar contacts
    wildcats: Wildcat # Batched Wildcat states

    ## Shared information
    passive_sonar_rows: jnp.ndarray # (B, N_ki + N_ak): unique reported row indices in increasing order; each indicates one or more submarines; 24 pads unused slots
    passive_sonar_cols: jnp.ndarray # (B, N_ki + N_ak): unique reported column indices in increasing order; each indicates one or more submarines; 24 pads unused slots  
    sub_colored_squares: jnp.ndarray # (B, 5, 5): boolean mask of coloured zones where submarine presence has been announced
    rise_contacts: jnp.ndarray # (B, N_ki + N_ak, 2): submarine mast/snorkel contact positions (x, y) in randomly assigned slots to conceal unit identity; (-1, -1) indicates an unused slot
    slameye_contacts: jnp.ndarray # (B, N_ak, 2): SLAMEYE contact positions (x, y) in randomly assigned slots to conceal unit identity; (-1, -1) indicates an unused slot

    ## BLUE units detected by RED
    periscope_contacts_id: jnp.ndarray # (B, N_ki + N_ak, N_blue_vessels): BLUE-unit IDs aligned with each submarine's periscope contact slots; Kilos first, then Akulas; N_blue_vessels indicates an unused slot
    active_sensor_contacts_id: jnp.ndarray # (B, N_ki + N_ak, N_blue_vessels): BLUE-unit IDs aligned with each submarine's active-sonar contact slots; Kilos first, then Akulas; N_blue_vessels indicates an unused slot

    rise_contact_detectors: jnp.ndarray # (B, N_ki + N_ak, N_me + N_wi): successful aircraft detectors aligned with contact slots; Merlins first, then Wildcats
    slameye_contact_detectors: jnp.ndarray # (B, N_ak, N_me + N_wi): successful aircraft detectors aligned with contact slots; Merlins first, then Wildcats

##############################################################################################################
## Submarines
#

class Kilo_SSK(NamedTuple):

    active: jnp.ndarray # (B, N_ki): whether the submarine is active
    position: jnp.ndarray # (B, N_ki, 2): continuous board coordinates (x, y), including half-square positions
    grid_position: jnp.ndarray # (B, N_ki, 2): rounded integer board-square coordinates (x, y)
    course: jnp.ndarray # (B, N_ki, 2): current course (dx, dy), with components in {-1, 0, 1}
    speed: jnp.ndarray # (B, N_ki): current speed in squares per turn
    depth: jnp.ndarray # (B, N_ki): current depth layer; 0 = shallow, 1 = deep

    mast_exposed: jnp.ndarray # (B, N_ki): whether a mast or snorkel has been exposed this turn; reset at turn start; only the first exposure triggers a detection roll
    battery: jnp.ndarray # (B, N_ki): remaining battery charge as units; moving at 15 kts consumes one-third of full capacity per turn
    snorting: jnp.ndarray # (B, N_ki): whether snorting to recharge the battery, exposing the snorkel above the surface
    periscope_used: jnp.ndarray # (B, N_ki): whether periscope search was used this turn; reset at round-end

    active_sonar_used: jnp.ndarray # (B, N_ki): whether active-sonar search was used this turn; reset at round-end

    torpedoes_turn_ammo: jnp.ndarray # (B, N_ki): remaining torpedoes allowed this turn
    torpedoes_remaining: jnp.ndarray # (B, N_ki): remaining torpedoes
    torpedo_hit_rolls: jnp.ndarray # (B, N_ki, N_ki_shots): hit-roll results in firing order this turn; False for misses or unused slots

    health: jnp.ndarray # (B, N_ki): remaining health points

    periscope_contacts: jnp.ndarray # (B, N_ki, N_blue_vessels, 2): contact positions (x, y) in randomly assigned slots; (-1, -1) indicates an unused slot
    periscope_classification: jnp.ndarray # (B, N_ki, N_blue_vessels): classification aligned with periscope_contacts; 0 = frigate, 1 = Wave Class, 2 = merchant vessel; -1 indicates an unused slot
    active_sensor_contacts: jnp.ndarray # (B, N_ki, N_blue_vessels, 2): surface-vessel contact positions (x, y) in randomly assigned slots to conceal unit identity; (-1, -1) indicates an unused slot

##

class Akula_SSN(NamedTuple):

    active: jnp.ndarray # (B, N_ak): whether the submarine is active
    position: jnp.ndarray # (B, N_ak, 2): continuous board coordinates (x, y), including half-square positions
    grid_position: jnp.ndarray # (B, N_ak, 2): rounded integer board-square coordinates (x, y)
    course: jnp.ndarray # (B, N_ak, 2): current course (dx, dy), with components in {-1, 0, 1}
    speed: jnp.ndarray # (B, N_ak): current speed in squares per turn
    depth: jnp.ndarray # (B, N_ak): current depth layer; 0 = shallow, 1 = deep

    mast_exposed: jnp.ndarray # (B, N_ak): whether a mast has been exposed this turn; reset at turn start; only the first exposure triggers a detection roll
    periscope_used: jnp.ndarray # (B, N_ak): whether periscope search was used this turn; reset at round-end

    active_sonar_used: jnp.ndarray # (B, N_ak): whether active-sonar search was used this turn; reset at round-end

    torpedoes_turn_ammo: jnp.ndarray # (B, N_ak): remaining torpedoes allowed this turn
    torpedoes_remaining: jnp.ndarray # (B, N_ak): remaining torpedoes
    torpedo_hit_rolls: jnp.ndarray # (B, N_ak, N_ak_shots): hit-roll results in firing order this turn; False for misses or unused slots
    cruise_missiles_turn_ammo: jnp.ndarray # (B, N_ak): remaining cruise missiles allowed this turn
    cruise_missiles_remaining: jnp.ndarray # (B, N_ak): remaining cruise missiles
    cruise_missile_hit_rolls: jnp.ndarray # (B, N_ak, N_ak_missile_shots): hit-roll results in firing order this turn; False for misses or unused slots

    health: jnp.ndarray # (B, N_ak): remaining health points

    periscope_contacts: jnp.ndarray # (B, N_ak, N_blue_vessels, 2): contact positions (x, y) in randomly assigned slots; (-1, -1) indicates an unused slot
    periscope_classification: jnp.ndarray # (B, N_ak, N_blue_vessels): classification aligned with periscope_contacts; 0 = frigate, 1 = Wave Class, 2 = merchant vessel; -1 indicates an unused slot
    active_sensor_contacts: jnp.ndarray # (B, N_ak, N_blue_vessels, 2): surface-vessel contact positions (x, y) in randomly assigned slots to conceal unit identity; (-1, -1) indicates an unused slot

##

class NonSub(NamedTuple):

    active: jnp.ndarray # (B, N_no): whether the NonSub is active
    grid_position: jnp.ndarray # (B, N_no, 2): fixed integer board-square coordinates (x, y), selected during deployment
    health: jnp.ndarray # (B, N_no): remaining health points

##############################################################################################################
## Evader class
#

class Evader(NamedTuple):
    """RED units and everything RED knows."""

    ## Units
    kilo_ssks: Kilo_SSK # Batched Kilo states and sensor contacts
    akula_ssns: Akula_SSN # Batched Akula states and sensor contacts
    nonsubs: NonSub # Batched NonSub states
    # Waterspace management
    vert_div: jnp.ndarray # (B, N_vert_div): positions of vertical waterspace boundaries
    hori_div: jnp.ndarray # (B, N_hori_div): positions of horizontal waterspace boundaries
    shde_div: jnp.ndarray # (B, (N_vert_div + 1) * (N_hori_div + 1), N_depth): allocated submarine IDs, Kilos first then Akulas; depth-axis index 0 = shallow, 1 = deep; N_ki + N_ak means unallocated
   
    ## Shared information
    comms_broadcast_done: jnp.ndarray # (B, 1): whether RED performed a comms broadcast this turn; reset at round-end
    passive_sonar_rows: jnp.ndarray # (B, N_fr + N_wa + N_mv): unique reported surface-vessel row indices in increasing order; each indicates one or more vessels; 24 pads unused slots
    passive_sonar_cols: jnp.ndarray # (B, N_fr + N_wa + N_mv): unique reported surface-vessel column indices in increasing order; each indicates one or more vessels; 24 pads unused slots
    heli_colored_squares: jnp.ndarray # (B, 5, 5): boolean mask of coloured zones where helicopter presence has been announced
    announced_frigates: jnp.ndarray # (B, N_fr, 2): frigate positions announced due to LFAS use; (-1, -1) indicates an unused slot
    mtls_squares: jnp.ndarray # (B, N_fr * 2, 2): target-square coordinates per MTLS torpedo, in firing order; (-1, -1) indicates an unused slot
    mtls_targets: jnp.ndarray # (B, N_fr * 2): targeted RED-unit IDs aligned with mtls_squares; N_red_units indicates an unused slot
    merlin_squares: jnp.ndarray # (B, N_me, 2, 2): Merlin positions announced at each of its two possible dips; (-1, -1) indicates an unused slot
    heli_squares: jnp.ndarray # (B, (N_me + N_wi) * 2, 2): helicopter drop positions per Stingray, in firing order; (-1, -1) indicates an unused slot
    heli_target_squares: jnp.ndarray # (B, (N_me + N_wi) * 2, 2): target-square coordinates aligned with heli_squares; (-1, -1) indicates an unused slot
    heli_targets: jnp.ndarray # (B, (N_me + N_wi) * 2): targeted RED-unit IDs aligned with heli_squares; N_red_units indicates an unused slot
        
    ## RED units detected by BLUE
    lfas_contacts_id: jnp.ndarray # (B, N_fr, N_red_units): RED-unit IDs aligned with each frigate's LFAS contact slots; N_red_units indicates an unused slot
    dip_contacts_id: jnp.ndarray # (B, N_me, 2, N_red_units): RED-unit IDs aligned with each Merlin's two dip contact lists; N_red_units indicates an unused slot
    rise_contacts_id: jnp.ndarray # (B, N_ki + N_ak): RED-unit IDs aligned with BLUE's mast/snorkel contact slots; N_red_units indicates an unused slot
    slameye_contacts_id: jnp.ndarray # (B, N_ak): RED-unit IDs aligned with BLUE's SLAMEYE contact slots; N_red_units indicates an unused slot

##############################################################################################################
## Searcher actions
#

class Deployment_Searcher(NamedTuple):
                
    sample_pos_fr: jnp.ndarray
    sample_pos_wa: jnp.ndarray 
    sample_pos_mv: jnp.ndarray 

    sample_host_me: jnp.ndarray # (B, N_me): host-ship indices, frigates first then Wave Class RFAs
    sample_host_wi: jnp.ndarray # (B, N_wi): host-frigate indices
##

class Outcome_Searcher(NamedTuple):

    # Frigates
    speed_fr: jnp.ndarray # (B, N_fr): frigate speed in squares per turn
    course_fr: jnp.ndarray # (B, N_fr, 2): frigate course (dx, dy), with components in {-1, 0, 1}
    # Wave Class
    speed_wa: jnp.ndarray # (B, N_wa): Wave Class speed in squares per turn
    course_wa: jnp.ndarray # (B, N_wa, 2): Wave Class course (dx, dy), with components in {-1, 0, 1}
    # Announce rows or cols
    rows_passive_sonar: jnp.ndarray # (B, N_fr + N_wa + N_mv): indices for rows; 24 means no announcement  
    cols_passive_sonar: jnp.ndarray # (B, N_fr + N_wa + N_mv): indices for cols; 24 means no announcement
    # Frigates LFAS and MTLS
    lfas_on: jnp.ndarray # (B, N_fr): whether each frigate used LFAS
    lfas_det: jnp.ndarray # (B, N_fr, 7, 7): PossSub contact counts per square in the area centred on each frigate
    mtls_shots: jnp.ndarray # (B, N_fr, 2): sensor-contact index targeted by each shot within the frigate's 3x3 area; (N_fr + N_me) * N_red_units means no shot
    # RED eyes only
    damage_ki_fr: jnp.ndarray # (B, N_ki): total damage to each Kilo from frigate MTLS attacks
    damage_ak_fr: jnp.ndarray # (B, N_ak): total damage to each Akula from frigate MTLS attacks
    damage_no_fr: jnp.ndarray # (B, N_no): total damage to each NonSub from frigate MTLS attacks
    # Merlin on deck
    afbf_me: jnp.ndarray # (B, N_me): whether AF/BF servicing started
    launch_me: jnp.ndarray # (B, N_me): whether launch was successful
    etbol_me: jnp.ndarray # (B, N_me): time until available following a failed launch
    ammo_me: jnp.ndarray # (B, N_me): number of Stingray torpedoes carried at launch
    recover_on_fr_me: jnp.ndarray # (B, N_me): index of frigate recovered on; N_fr means no recovery on a frigate
    recover_on_wa_me: jnp.ndarray # (B, N_me): index of Wave Class recovered on; N_wa means no recovery on a Wave Class
    resupply_me: jnp.ndarray # (B, N_me): whether refuelling and rearming started
    # Merlin movement
    movement_me: jnp.ndarray # (B, N_me, 7, 2): trajectory positions (x, y) at each of the seven steps
    dip_me: jnp.ndarray # (B, N_me, 7): whether dipping during each step; each block of three consecutive dipping steps completes one dip
    dip_det_me: jnp.ndarray # (B, N_me, 3, 24, 24): contact counts per Merlin and square; channels 0 = PossSub, 1 = Sub, 2 = NonSub
    torpedo_aim_me: jnp.ndarray # (B, N_me, N_me_ammo, 7): sensor-contact index targeted within the Merlin's square, per ammunition slot and step; (N_fr + N_me) * N_red_units means no shot
    torpedo_hit_me: jnp.ndarray # (B, N_me, N_me_ammo): whether each torpedo hit its target; False if not fired
    # RED eyes only
    damage_ki_me: jnp.ndarray # (B, N_ki): total damage to each Kilo from Merlin attacks
    damage_ak_me: jnp.ndarray # (B, N_ak): total damage to each Akula from Merlin attacks
    damage_no_me: jnp.ndarray # (B, N_no): total damage to each NonSub from Merlin attacks
    # Wildcat on deck
    afbf_wi: jnp.ndarray # (B, N_wi): whether AF/BF servicing started
    launch_wi: jnp.ndarray # (B, N_wi): whether launch was successful
    etbol_wi: jnp.ndarray # (B, N_wi): time until available following a failed launch
    ammo_wi: jnp.ndarray # (B, N_wi): number of Stingray torpedoes carried at launch
    recover_on_fr_wi: jnp.ndarray # (B, N_wi): index of frigate recovered on; N_fr means no recovery
    resupply_wi: jnp.ndarray # (B, N_wi): whether refuelling and rearming started
    # Wildcat movement
    movement_wi: jnp.ndarray # (B, N_wi, 7, 2): trajectory positions (x, y) at each of the seven steps
    torpedo_aim_wi: jnp.ndarray # (B, N_wi): number of torpedoes fired by each Wildcat
    torpedo_hit_wi: jnp.ndarray # (B, N_wi): number of successful torpedo hits by each Wildcat
    # RED eyes only
    damage_ki_wi: jnp.ndarray # (B, N_ki): total damage to each Kilo from Wildcat attacks
    damage_ak_wi: jnp.ndarray # (B, N_ak): total damage to each Akula from Wildcat attacks
    damage_no_wi: jnp.ndarray # (B, N_no): total damage to each NonSub from Wildcat attacks
    
##############################################################################################################
## Evader actions
#

class Deployment_Evader(NamedTuple):
    
    sample_pos_ki: jnp.ndarray 
    sample_pos_ak: jnp.ndarray
    sample_pos_no: jnp.ndarray

    # Waterspace management
    vert_div: jnp.ndarray # (B, N_vert_div): positions of vertical waterspace boundaries
    hori_div: jnp.ndarray # (B, N_hori_div): positions of horizontal waterspace boundaries
    shde_div: jnp.ndarray # (B, (N_vert_div + 1) * (N_hori_div + 1), N_depth): allocated submarine IDs, Kilos first then Akulas; depth-axis index 0 = shallow, 1 = deep; N_ki + N_ak means unallocated

##

class Outcome_Evader(NamedTuple):
  
    # Kilo
    speed_ki: jnp.ndarray # (B, N_ki): Kilo speed in squares per turn
    course_ki: jnp.ndarray # (B, N_ki, 2): Kilo course (dx, dy), with components in {-1, 0, 1}
    # Akula
    speed_ak: jnp.ndarray # (B, N_ak): Akula speed in squares per turn
    course_ak: jnp.ndarray # (B, N_ak, 2): Akula course (dx, dy), with components in {-1, 0, 1}
    # Announce rows or cols
    rows_passive_sonar: jnp.ndarray # (B, N_rows_div): announced row indices; -1 means no announcement
    cols_passive_sonar: jnp.ndarray # (B, N_cols_div): announced column indices; -1 means no announcement
    # Waterspace management
    vertical_divide: jnp.ndarray # (B, N_vert_div): positions of vertical WSM boundaries
    horizontal_divide: jnp.ndarray # (B, N_hori_div): positions of horizontal WSM boundaries
    shallow_deep_divide: jnp.ndarray # (B, (N_vert_div + 1) * (N_hori_div + 1), N_depth): submarine allocation for each region and depth layer
    comms_broadcast: jnp.ndarray # (B, 1): whether WSM communication occurred; both submarines must have their communications masts raised
    # Kilo action
    mast_raise_ki: jnp.ndarray # (B, N_ki): whether each Kilo exposed a mast or snorkel during the round
    snort_ki: jnp.ndarray # (B, N_ki): whether each Kilo snorted to recharge its battery
    periscope_on_ki: jnp.ndarray # (B, N_ki): whether each Kilo used its periscope
    periscope_det_ki: jnp.ndarray # (B, N_ki, 3, 5, 5): detected ship counts in the area centred on each Kilo; channels 0 = frigate, 1 = Wave Class, 2 = merchant vessel
    active_sonar_on_ki: jnp.ndarray # (B, N_ki): whether each Kilo used active sonar
    active_sonar_det_ki: jnp.ndarray # (B, N_ki, 24, 24): boolean mask of squares where each Kilo detected a surface vessel using active sonar
    torpedo_aim_ki: jnp.ndarray # (B, N_ki, 3, 3): number of torpedoes fired at each square in the area centred on each Kilo
    torpedo_hit_ki: jnp.ndarray # (B, N_ki, 3, 3): number of successful torpedo hits at each square in the area centred on each Kilo
    # BLUE eyes only
    mast_raise_det_ki: jnp.ndarray # (B, N_ki): whether BLUE detected each Kilo's mast or snorkel exposure this round
    damage_fr_ki: jnp.ndarray # (B, N_fr): total damage to each frigate from Kilo attacks
    damage_wa_ki: jnp.ndarray # (B, N_wa): total damage to each Wave Class from Kilo attacks
    damage_mv_ki: jnp.ndarray # (B, N_mv): total damage to each merchant vessel from Kilo attacks
    # Akula action
    mast_raise_ak: jnp.ndarray # (B, N_ak): whether each Akula exposed a mast during the round
    periscope_on_ak: jnp.ndarray # (B, N_ak): whether each Akula used its periscope
    periscope_det_ak: jnp.ndarray # (B, N_ak, 3, 5, 5): detected ship counts in the area centred on each Akula; channels 0 = frigate, 1 = Wave Class, 2 = merchant vessel
    active_sonar_on_ak: jnp.ndarray # (B, N_ak): whether each Akula used active sonar
    active_sonar_det_ak: jnp.ndarray # (B, N_ak, 24, 24): boolean mask of squares where each Akula detected a surface vessel using active sonar
    torpedo_aim_ak: jnp.ndarray # (B, N_ak, 3, 3): number of torpedoes fired at each square in the area centred on each Akula
    torpedo_hit_ak: jnp.ndarray # (B, N_ak, 3, 3): number of successful torpedo hits at each square in the area centred on each Akula
    cruise_missile_aim_ak: jnp.ndarray # (B, N_ak, 13, 13): number of cruise missiles fired at each square in the area centred on each Akula
    cruise_missile_hit_ak: jnp.ndarray # (B, N_ak, 13, 13): number of successful cruise-missile hits at each square in the area centred on each Akula
    # BLUE eyes only
    mast_raise_det_ak: jnp.ndarray # (B, N_ak): whether BLUE detected each Akula's mast exposure this round
    damage_fr_ak: jnp.ndarray # (B, N_fr): total damage to each frigate from Akula attacks
    damage_wa_ak: jnp.ndarray # (B, N_wa): total damage to each Wave Class from Akula attacks
    damage_mv_ak: jnp.ndarray # (B, N_mv): total damage to each merchant vessel from Akula attacks
            
##############################################################################################################
## Gamestate
#

class GameState(NamedTuple):

    ## Step, time, and done
    round: jnp.ndarray                   # (B, 1): current round
    turn: jnp.ndarray                   # (B, 1): current turn (0: BLUE, 1: RED)
    time: jnp.ndarray                   # (B, 1): elapsed game time in minutes  
    done: jnp.ndarray                   # (B, 1): whether the game has ended
  
    ## TEAM Searcher
    searcher: Searcher

    ## TEAM Evader
    evader: Evader

#####################################################################################################################################################
## Reward classes
#

class Reward_Core(NamedTuple):
    # rewards that we want to optimize for
    total: jnp.ndarray # sum of the below
    finish_line_meu: jnp.ndarray #
    
##

class Reward_Heuristics(NamedTuple):
    # curriculum learning rewards
    total:                        jnp.ndarray # Sum of the below
    meu_down:              jnp.ndarray | None = None # Reward when MEU moves down    
    shots_fired:              jnp.ndarray | None = None    
    unit_eliminated:              jnp.ndarray | None = None    
    sonar_dip_hit:          jnp.ndarray | None = None
    LFAS_hit:             jnp.ndarray | None = None # Nose radar hit
    periscope_hit:             jnp.ndarray | None = None # Minimum relative angle to enemy planes
    active_sonar_hit: jnp.ndarray | None = None
    
##############################################################################################################