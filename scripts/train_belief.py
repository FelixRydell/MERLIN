
#####################################################################################################################################################
## Training file
#####################################################################################################################################################

#####################################################################################################################################################
## Imports 
## 

## Local

from source.project.main.loop_belief import training_loop_belief

#####################################################################################################################################################
## Run
## 

def main() -> None:

    belief_config = {
        # Initialize 
        "path to checkpoint": None,   
        # Train belief
        "BLUE train belief": { 
            "train": True, 
            "optimization": "std",
            "architecture": "std",
        },
        "RED_ train belief": { 
            "train": False,
            "optimization": None, 
            "architecture": None,
        }, 
        # Choose batch size
        'batch size': 64,
        # Number of hours where we collect trajectories 
        'collection window': 0.5, # Hours 
        # Number of optimization steps
        'optimization step length': 128,
        # Number of training iterations
        'epochs': 1000,
        # How often to reuse self-play data before collect new
        'reuse': 4, 
        # key
        'seed': 1,
        # What to print
        'print dictionary': {
            'epoch percentage': 0.1, 
            'save and print interval': 50,        
            'belief rollout stats': True, 
            'belief train step stats': True,   
            'base rollout, belief rollout, and training time': True, 
            'peak memory': True, 
            'parameter change': True,
        }
    }
    
    # Call training loop
    training_loop_belief(belief_config)
   
##

if __name__ == '__main__':
    main()

#####################################################################################################################################################

