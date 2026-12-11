{
    "patcher": {
        "fileversion": 1,
        "appversion": {
            "major": 9,
            "minor": 2,
            "revision": 1,
            "architecture": "x64",
            "modernui": 1
        },
        "classnamespace": "box",
        "rect": [ 100.0, 100.0, 1100.0, 800.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal reed/jet multi-input test",
        "digest": "One stopped tube, two wind players: a reed and a jet.",
        "boxes": [
            {
                "box": {
                    "id": "obj-lbl",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 20.0, 760.0, 33.0 ],
                    "text": "The hybrid wind -- one stopped tube driven by BOTH a reed (ex 1, mouth pressure in kPa) and an air jet (ex 2, speed in m/s): two pitch agents on one resonator. Key clicks tap input 1 (pos 0.5), a breath leak whispers at input 2 (pos 0.1); pickups at the bell and the mouthpiece."
                }
            },
            {
                "box": {
                    "id": "obj-lb",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 40.0, 40.0, 60.0, 22.0 ],
                    "text": "loadbang"
                }
            },
            {
                "box": {
                    "id": "obj-bang",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 60.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dec",
                    "linecount": 2,
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 3,
                    "outlettype": [ "jit_matrix", "jit_matrix", "" ],
                    "patching_rect": [ 40.0, 100.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 1 @count 12 @damping 1 @dampbeta 1"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 4,
                    "numoutlets": 3,
                    "outlettype": [ "signal", "signal", "anything" ],
                    "patching_rect": [ 40.0, 160.0, 671.0, 22.0 ],
                    "text": "mlmat.modal~ 2 2 @gain 0.01 @exciters reed jet"
                }
            },
            {
                "box": {
                    "id": "obj-t-strike",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 230.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-metro",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 70.0, 230.0, 63.0, 22.0 ],
                    "text": "metro 500"
                }
            },
            {
                "box": {
                    "id": "obj-click",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "signal" ],
                    "patching_rect": [ 140.0, 230.0, 50.0, 22.0 ],
                    "text": "click~"
                }
            },
            {
                "box": {
                    "id": "obj-l-strike",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 205.0, 276.0, 20.0 ],
                    "text": "input 1 (click): woodwind key clicks at the midpoint"
                }
            },
            {
                "box": {
                    "id": "obj-noise",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "signal" ],
                    "patching_rect": [ 240.0, 230.0, 50.0, 22.0 ],
                    "text": "noise~"
                }
            },
            {
                "box": {
                    "id": "obj-in2gain",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 300.0, 230.0, 22.0, 60.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-l-in2",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 240.0, 205.0, 314.0, 20.0 ],
                    "text": "input 2 (noise): a breath leak at the bell, through the fader"
                }
            },
            {
                "box": {
                    "id": "obj-state-ex",
                    "linecount": 2,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 100.0, 40.0, 400.0, 35.0 ],
                    "text": "ex 1 pos 0.98, ex 1 stiff 8, ex 1 pressure 0, ex 1 mass 0, ex 2 pos 0.9, ex 2 dist 10, ex 2 speed 12, ex 2 pressure 0.5"
                }
            },
            {
                "box": {
                    "id": "obj-state-io",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 100.0, 62.0, 495.0, 22.0 ],
                    "text": "pickup 1 pos 0.1 0.5, pickup 2 pos 0.9 0.5, input 1 pos 0.5, input 2 pos 0.1, input 2 width 0.1"
                }
            },
            {
                "box": {
                    "id": "obj-gainl",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 300.0, 520.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-gainr",
                    "maxclass": "gain~",
                    "multichannelvariant": 0,
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 420.0, 520.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 620.0, 45.0, 45.0 ]
                }
            },
            {
                "box": {
                    "attr": "gain",
                    "id": "obj-gainui",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 603.0, 130.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-mouth",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 500.0, 470.0, 160.0, 24.0 ],
                    "size": 10.0
                }
            },
            {
                "box": {
                    "id": "obj-m-mouth",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 500.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 1 pressure $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-mouth",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 500.0, 445.0, 160.0, 20.0 ],
                    "text": "reed mouth pressure (kPa)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-jspeed",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 680.0, 470.0, 160.0, 24.0 ],
                    "size": 40.0
                }
            },
            {
                "box": {
                    "id": "obj-m-jspeed",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 680.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 2 speed $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-jspeed",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 680.0, 445.0, 160.0, 20.0 ],
                    "text": "jet speed (m/s)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-jdrive",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 860.0, 470.0, 160.0, 24.0 ],
                    "size": 3.0
                }
            },
            {
                "box": {
                    "id": "obj-m-jdrive",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 860.0, 500.0, 160.0, 22.0 ],
                    "text": "ex 2 pressure $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-obj-s-jdrive",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 860.0, 445.0, 160.0, 20.0 ],
                    "text": "jet drive"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-in1g",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 335.0, 120.0, 24.0 ],
                    "size": 5.0
                }
            },
            {
                "box": {
                    "id": "obj-s-in1g-m",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 40.0, 365.0, 120.0, 22.0 ],
                    "text": "input 1 gain $1"
                }
            },
            {
                "box": {
                    "id": "obj-s-in1g-l",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 310.0, 149.0, 20.0 ],
                    "text": "input 1 gain (the click trim)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-in2g",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 240.0, 335.0, 120.0, 24.0 ],
                    "size": 5.0
                }
            },
            {
                "box": {
                    "id": "obj-s-in2g-m",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 240.0, 365.0, 120.0, 22.0 ],
                    "text": "input 2 gain $1"
                }
            },
            {
                "box": {
                    "id": "obj-s-in2g-l",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 240.0, 310.0, 154.0, 20.0 ],
                    "text": "input 2 gain (the noise trim)"
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-bang", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-click", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 3 ],
                    "source": [ "obj-dec", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 0 ],
                    "source": [ "obj-gainl", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dac", 1 ],
                    "source": [ "obj-gainr", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-gainui", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-in2gain", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "order": 2,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-state-ex", 0 ],
                    "order": 1,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-state-io", 0 ],
                    "order": 0,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-jdrive", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-jspeed", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-mouth", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-click", 0 ],
                    "source": [ "obj-metro", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gainl", 0 ],
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gainr", 0 ],
                    "source": [ "obj-modal", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-in2gain", 0 ],
                    "source": [ "obj-noise", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-s-in1g-m", 0 ],
                    "source": [ "obj-s-in1g", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-s-in1g-m", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-s-in2g-m", 0 ],
                    "source": [ "obj-s-in2g", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-s-in2g-m", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-jdrive", 0 ],
                    "source": [ "obj-s-jdrive", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-jspeed", 0 ],
                    "source": [ "obj-s-jspeed", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-mouth", 0 ],
                    "source": [ "obj-s-mouth", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-state-ex", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-state-io", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-metro", 0 ],
                    "source": [ "obj-t-strike", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}