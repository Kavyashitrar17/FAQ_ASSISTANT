"""
Troubleshooting flow definitions.

Pure data — no logic lives here. TroubleshootingManager interprets these
structures. Keeping this separate makes it trivial for support/product
teams to add or edit flows without touching engine code.

Step shape
----------
{
    "id": str,                     # unique within the flow
    "type": "instruction" | "question",
    "prompt": str,                 # what we say to the user
    "options": Optional[List[str]] # shown to the user for "question" steps
    "next": Optional[str],         # default next step id (None => escalate)
    "branches": Optional[Dict[str, str]],
        # for "question" steps: maps a normalized answer keyword -> next step id
        # e.g. {"red": "los_red_check_fiber", "green": "wifi_signal_check"}
    "context_key": Optional[str],
        # if set, the user's raw branch answer is stored under
        # collected_context[context_key] for later reference
}

Flow shape
----------
{
    "label": str,           # human-readable issue name
    "start": str,           # id of first step
    "steps": Dict[str, step]
}
"""

from typing import Dict, Any

FLOWS: Dict[str, Dict[str, Any]] = {

    # ------------------------------------------------------------------
    "slow_internet": {
        "label": "Slow Internet",
        "start": "router_restart",
        "steps": {
            "router_restart": {
                "id": "router_restart",
                "type": "instruction",
                "prompt": "Please restart your router (power off, wait 10 seconds, power on).",
                "next": "check_cables",
            },
            "check_cables": {
                "id": "check_cables",
                "type": "instruction",
                "prompt": "Please check that the fiber/LAN cable is firmly connected at both ends.",
                "next": "check_los",
            },
            "check_los": {
                "id": "check_los",
                "type": "question",
                "prompt": "Please check the LOS light on your router. Is it:",
                "options": ["Red", "Green", "Off"],
                "context_key": "los_light",
                "branches": {
                    "red": "los_red_escalation_hint",
                    "off": "los_red_escalation_hint",
                    "green": "check_wifi_signal",
                },
                "next": "check_wifi_signal",
            },
            "los_red_escalation_hint": {
                "id": "los_red_escalation_hint",
                "type": "instruction",
                "prompt": (
                    "A red or off LOS light usually indicates a fiber line issue on our end, "
                    "not your equipment. I recommend raising a service request so a technician "
                    "can inspect the fiber line."
                ),
                "next": None,
                "auto_close": True,
            },
            "check_wifi_signal": {
                "id": "check_wifi_signal",
                "type": "instruction",
                "prompt": "Let's check your Wi-Fi signal — please move closer to the router and reload a webpage or speed test.",
                "next": "reset_modem",
            },
            "reset_modem": {
                "id": "reset_modem",
                "type": "instruction",
                "prompt": "Please do a full factory reset of the modem using the reset pin for 10 seconds.",
                "next": None,
            },
        },
    },

    # ------------------------------------------------------------------
    "no_internet": {
        "label": "No Internet",
        "start": "check_power",
        "steps": {
            "check_power": {
                "id": "check_power",
                "type": "question",
                "prompt": "Are the power and internet lights on your router lit up?",
                "options": ["Yes", "No"],
                "context_key": "power_lights",
                "branches": {
                    "no": "check_power_cable",
                    "yes": "router_restart",
                },
                "next": "router_restart",
            },
            "check_power_cable": {
                "id": "check_power_cable",
                "type": "instruction",
                "prompt": "Please make sure the power adapter is firmly plugged into both the router and the wall socket.",
                "next": "router_restart",
            },
            "router_restart": {
                "id": "router_restart",
                "type": "instruction",
                "prompt": "Please restart your router (power off, wait 10 seconds, power on).",
                "next": "check_los",
            },
            "check_los": {
                "id": "check_los",
                "type": "question",
                "prompt": "Please check the LOS light on your router. Is it:",
                "options": ["Red", "Green", "Off"],
                "context_key": "los_light",
                "branches": {
                    "red": "escalate_fiber_issue",
                    "off": "escalate_fiber_issue",
                    "green": "check_cables",
                },
                "next": "check_cables",
            },
            "escalate_fiber_issue": {
                "id": "escalate_fiber_issue",
                "type": "instruction",
                "prompt": (
                    "A red or off LOS light points to a fiber line issue that needs a technician visit."
                ),
                "next": None,
                "auto_close": True,
            },
            "check_cables": {
                "id": "check_cables",
                "type": "instruction",
                "prompt": "Please check that all cables are firmly connected at both ends.",
                "next": None,
            },
        },
    },

    # ------------------------------------------------------------------
    "wifi_disconnects": {
        "label": "WiFi Disconnects",
        "start": "router_restart",
        "steps": {
            "router_restart": {
                "id": "router_restart",
                "type": "instruction",
                "prompt": "Please restart your router (power off, wait 10 seconds, power on).",
                "next": "check_device_count",
            },
            "check_device_count": {
                "id": "check_device_count",
                "type": "instruction",
                "prompt": "Please check how many devices are currently connected to your Wi-Fi — too many devices can cause drops.",
                "next": "check_interference",
            },
            "check_interference": {
                "id": "check_interference",
                "type": "instruction",
                "prompt": "Please move the router away from microwaves, cordless phones, or thick walls that may cause interference.",
                "next": "update_firmware",
            },
            "update_firmware": {
                "id": "update_firmware",
                "type": "instruction",
                "prompt": "Please check the router's admin panel for a firmware update and install it if available.",
                "next": None,
            },
        },
    },

    # ------------------------------------------------------------------
    "los_red": {
        "label": "LOS Red",
        "start": "check_cable_seated",
        "steps": {
            "check_cable_seated": {
                "id": "check_cable_seated",
                "type": "instruction",
                "prompt": "Please ensure the fiber cable is firmly seated in the ONT/router port and isn't bent sharply.",
                "next": "router_restart",
            },
            "router_restart": {
                "id": "router_restart",
                "type": "instruction",
                "prompt": "Please restart your router (power off, wait 10 seconds, power on).",
                "next": "recheck_los",
            },
            "recheck_los": {
                "id": "recheck_los",
                "type": "question",
                "prompt": "After restarting, is the LOS light now green?",
                "options": ["Yes", "No"],
                "context_key": "los_after_restart",
                "branches": {
                    "yes": "los_resolved",
                    "no": "escalate_technician",
                },
                "next": "escalate_technician",
            },
            "los_resolved": {
                "id": "los_resolved",
                "type": "instruction",
                "prompt": "Great — your fiber connection looks healthy now. Let us know if the issue comes back.",
                "next": None,
                "auto_close": True,
            },
            "escalate_technician": {
                "id": "escalate_technician",
                "type": "instruction",
                "prompt": "This indicates a line-level fault. A technician visit is required to fix the fiber connection.",
                "next": None,
                "auto_close": True,
            },
        },
    },

    # ------------------------------------------------------------------
    "sim_not_working": {
        "label": "SIM Not Working",
        "start": "check_sim_seated",
        "steps": {
            "check_sim_seated": {
                "id": "check_sim_seated",
                "type": "instruction",
                "prompt": "Please remove the SIM card, check it isn't damaged, and reinsert it firmly.",
                "next": "restart_phone",
            },
            "restart_phone": {
                "id": "restart_phone",
                "type": "instruction",
                "prompt": "Please restart your phone.",
                "next": "check_network_mode",
            },
            "check_network_mode": {
                "id": "check_network_mode",
                "type": "instruction",
                "prompt": "Please check that Airplane Mode is off and your network mode is set to Automatic/4G/5G.",
                "next": "try_another_device",
            },
            "try_another_device": {
                "id": "try_another_device",
                "type": "question",
                "prompt": "If possible, try the SIM in another phone. Does it work there?",
                "options": ["Yes", "No", "Can't try"],
                "context_key": "sim_other_device",
                "branches": {
                    "yes": "device_issue_hint",
                    "no": "sim_replacement",
                    "cant try": "sim_replacement",
                },
                "next": "sim_replacement",
            },
            "device_issue_hint": {
                "id": "device_issue_hint",
                "type": "instruction",
                "prompt": "Since the SIM works in another phone, the issue is likely with your device settings, not the SIM.",
                "next": None,
                "auto_close": True,
            },
            "sim_replacement": {
                "id": "sim_replacement",
                "type": "instruction",
                "prompt": "The SIM may be damaged or deactivated. I recommend visiting an Airtel store for a SIM replacement.",
                "next": None,
                "auto_close": True,
            },
        },
    },

    # ------------------------------------------------------------------
    "recharge_failed": {
        "label": "Recharge Failed",
        "start": "check_payment_method",
        "steps": {
            "check_payment_method": {
                "id": "check_payment_method",
                "type": "instruction",
                "prompt": "Please confirm your payment method (card/UPI/net banking) has sufficient balance and is active.",
                "next": "check_bank_debit",
            },
            "check_bank_debit": {
                "id": "check_bank_debit",
                "type": "question",
                "prompt": "Was the amount debited from your bank/UPI account, even though the recharge failed?",
                "options": ["Yes", "No"],
                "context_key": "amount_debited",
                "branches": {
                    "yes": "debited_not_credited",
                    "no": "retry_recharge",
                },
                "next": "retry_recharge",
            },
            "debited_not_credited": {
                "id": "debited_not_credited",
                "type": "instruction",
                "prompt": (
                    "If the amount was debited but the recharge wasn't credited, it's usually auto-refunded "
                    "within 5-7 business days. If not received, this needs escalation."
                ),
                "next": None,
                "auto_close": True,
            },
            "retry_recharge": {
                "id": "retry_recharge",
                "type": "instruction",
                "prompt": "Please try the recharge again using the Airtel Thanks app or website.",
                "next": None,
            },
        },
    },

    # ------------------------------------------------------------------
    "kyc_failed": {
        "label": "KYC Failed",
        "start": "check_document_clarity",
        "steps": {
            "check_document_clarity": {
                "id": "check_document_clarity",
                "type": "instruction",
                "prompt": "Please ensure the ID document photo is clear, well-lit, and not cropped when re-uploading.",
                "next": "check_name_match",
            },
            "check_name_match": {
                "id": "check_name_match",
                "type": "instruction",
                "prompt": "Please confirm the name and details entered exactly match your ID document.",
                "next": "retry_ekyc",
            },
            "retry_ekyc": {
                "id": "retry_ekyc",
                "type": "instruction",
                "prompt": "Please retry e-KYC via the Airtel Thanks app in good lighting with a stable internet connection.",
                "next": None,
            },
        },
    },

    # ------------------------------------------------------------------
    "dth_not_working": {
        "label": "DTH Not Working",
        "start": "check_dth_power",
        "steps": {
            "check_dth_power": {
                "id": "check_dth_power",
                "type": "instruction",
                "prompt": "Please confirm the set-top box is powered on and cables to the TV are firmly connected.",
                "next": "restart_stb",
            },
            "restart_stb": {
                "id": "restart_stb",
                "type": "instruction",
                "prompt": "Please restart the set-top box (power off, wait 10 seconds, power on).",
                "next": "check_signal_strength",
            },
            "check_signal_strength": {
                "id": "check_signal_strength",
                "type": "question",
                "prompt": "Please check the signal strength in the set-top box settings menu. Is it above 70%?",
                "options": ["Yes", "No"],
                "context_key": "dth_signal_ok",
                "branches": {
                    "yes": "check_recharge_status",
                    "no": "dish_alignment_issue",
                },
                "next": "check_recharge_status",
            },
            "dish_alignment_issue": {
                "id": "dish_alignment_issue",
                "type": "instruction",
                "prompt": "Low signal usually means the dish antenna needs realignment — this needs a technician visit.",
                "next": None,
                "auto_close": True,
            },
            "check_recharge_status": {
                "id": "check_recharge_status",
                "type": "instruction",
                "prompt": "Please confirm your DTH plan is active and not expired.",
                "next": None,
            },
        },
    },
}


# Fallback keyword matching, used only when the Slot Manager hasn't already
# resolved an `issue` slot to one of the keys above. Keeps issue detection
# resilient without touching the Intent Classifier.
ISSUE_KEYWORD_ALIASES = {
    "slow_internet": ["slow", "buffering", "lag", "speed"],
    "no_internet": ["no internet", "not working", "down", "no connection", "internet not working"],
    "wifi_disconnects": ["disconnect", "drops", "keeps dropping", "wifi keeps"],
    "los_red": ["los red", "los light red", "red light"],
    "sim_not_working": ["sim not working", "sim issue", "no signal", "invalid sim"],
    "recharge_failed": ["recharge failed", "recharge not", "payment failed"],
    "kyc_failed": ["kyc failed", "kyc rejected", "ekyc"],
    "dth_not_working": ["dth not working", "set top box", "stb", "no channels"],
}