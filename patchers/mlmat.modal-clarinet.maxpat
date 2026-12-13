{
    "patcher": {
        "fileversion": 1,
        "appversion": {
            "major": 9,
            "minor": 2,
            "revision": 2,
            "architecture": "x64",
            "modernui": 1
        },
        "classnamespace": "box",
        "rect": [ 34.0, 316.0, 1131.0, 1090.0 ],
        "bottomtoolbarpinned": 1,
        "description": "mlmat.modal clarinet test",
        "digest": "A reed-driven stopped tube -- the clarinet.",
        "boxes": [
            {
                "box": {
                    "id": "obj-17",
                    "maxclass": "dict.view",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 485.0, 547.0, 100.0, 100.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-16",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 2,
                    "outlettype": [ "", "" ],
                    "patching_rect": [ 462.0, 456.0, 65.0, 22.0 ],
                    "text": "route state"
                }
            },
            {
                "box": {
                    "id": "obj-14",
                    "linecount": 3,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 863.0, 144.0, 50.0, 49.0 ],
                    "text": "pitch 141.942202"
                }
            },
            {
                "box": {
                    "id": "obj-9",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 630.0, 137.0, 32.0, 22.0 ],
                    "text": "print"
                }
            },
            {
                "box": {
                    "format": 6,
                    "id": "obj-10",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 111.0, 267.0, 50.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-7",
                    "maxclass": "newobj",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "signal" ],
                    "patching_rect": [ 40.0, 326.5, 30.0, 22.0 ],
                    "text": "*~ 1"
                }
            },
            {
                "box": {
                    "fontface": 0,
                    "fontname": "Arial",
                    "fontsize": 12.0,
                    "id": "obj-5",
                    "maxclass": "number~",
                    "mode": 2,
                    "numinlets": 2,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "float" ],
                    "patching_rect": [ 124.0, 626.4, 129.0, 22.0 ],
                    "sig": 0.0
                }
            },
            {
                "box": {
                    "fontface": 0,
                    "fontname": "Arial",
                    "fontsize": 12.0,
                    "id": "obj-3",
                    "maxclass": "number~",
                    "mode": 2,
                    "numinlets": 2,
                    "numoutlets": 2,
                    "outlettype": [ "signal", "float" ],
                    "patching_rect": [ 112.0, 564.0, 129.0, 22.0 ],
                    "sig": 0.0
                }
            },
            {
                "box": {
                    "id": "obj-1",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 5,
                    "outlettype": [ "signal", "signal", "signal", "signal", "list" ],
                    "patching_rect": [ 141.0, 493.0, 149.0, 22.0 ],
                    "saved_object_attributes": {
                        "notebase": 0,
                        "notelist": [ 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100 ],
                        "pitchdetection": 1,
                        "retune": 1,
                        "use_16bit": [ 0 ]
                    },
                    "text": "retune~ @pitchdetection 1"
                }
            },
            {
                "box": {
                    "id": "obj-8",
                    "linecount": 3,
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 604.0, 208.0, 50.0, 49.0 ],
                    "text": "calib 351.828246"
                }
            },
            {
                "box": {
                    "format": 6,
                    "id": "obj-4",
                    "maxclass": "flonum",
                    "numinlets": 1,
                    "numoutlets": 2,
                    "outlettype": [ "", "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 811.0, 168.0, 50.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-2",
                    "maxclass": "button",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 78.0, 53.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-lbl",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 40.0, 20.0, 1905.0, 33.0 ],
                    "text": "The modal clarinet -- a reed valve self-oscillating against the stopped tube, with tone holes. The mouthpiece is the sealed end (position 1). Blow: below ~3 kPa only a faint breath noise, 3-8 kPa plays. FINGERING: each slider is a tone hole; open the topmost to shorten the pipe; the note glides while held. The reed's calibration constant derives itself from the parameter matrix's plane 3 (the decompose separates the tone-hole dissipation from the total decay) -- no extra wiring. Open holes also dissipate (@holeloss scales it): modes with antinodes at open holes damp fast, the fundamental is node-spared. REGISTER KEY: see its label for the honest per-fingering behavior."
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
                    "patching_rect": [ 141.0, 60.0, 560.0, 35.0 ],
                    "text": "mlmat.modal_decompose @structure tube @length 0.6 @radius 0.008 @sealed 1 @count 12 @damping 1 @dampbeta 1"
                }
            },
            {
                "box": {
                    "id": "obj-modal",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 3,
                    "outlettype": [ "signal", "signal", "anything" ],
                    "patching_rect": [ 40.0, 160.0, 732.0, 22.0 ],
                    "text": "mlmat.modal~ 2 @gain 0.005 @exciters reed"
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
                    "patching_rect": [ 315.0, 420.0, 22.0, 140.0 ]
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
                    "patching_rect": [ 435.0, 420.0, 22.0, 140.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-dac",
                    "maxclass": "ezdac~",
                    "numinlets": 2,
                    "numoutlets": 0,
                    "patching_rect": [ 288.5, 582.0, 45.0, 45.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-l-mouth",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 719.0, 83.0, 246.0, 33.0 ],
                    "text": "mouth pressure (kPa): 0 silent, ~3 speaks, past 8 (the reed's closing pressure) it chokes"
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
                    "patching_rect": [ 700.0, 110.0, 160.0, 24.0 ],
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
                    "patching_rect": [ 700.0, 140.0, 160.0, 22.0 ],
                    "text": "ex 1 pressure $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-reg",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 700.0, 200.0, 974.0, 33.0 ],
                    "text": "register key -- a touch at (2 + top hole)/3 (the fingering's twelfth node), depth 100 with the calib constant. Overblows cleanly on the low fingerings (425 with all holes closed, ~498 with the bottom hole open); the middle fingerings keep their fundamental (the holed modes are hybrids there -- a real register vent degrades as the pipe shortens, ours reproduces that)"
                }
            },
            {
                "box": {
                    "id": "obj-t-reg",
                    "maxclass": "toggle",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "int" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 700.0, 240.0, 24.0, 24.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-sel",
                    "maxclass": "newobj",
                    "numinlets": 3,
                    "numoutlets": 3,
                    "outlettype": [ "bang", "bang", "" ],
                    "patching_rect": [ 732.0, 240.0, 55.0, 22.0 ],
                    "text": "sel 1 0"
                }
            },
            {
                "box": {
                    "id": "obj-m-regon",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 794.0, 240.0, 180.0, 22.0 ],
                    "text": "touchdepth 100"
                }
            },
            {
                "box": {
                    "id": "obj-m-regoff",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 794.0, 270.0, 180.0, 22.0 ],
                    "text": "touchdepth 0"
                }
            },
            {
                "box": {
                    "attr": "gain",
                    "id": "obj-6",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 266.0, 285.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-hole1",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 700.0, 360.0, 18.0, 110.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-hole1",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 700.0, 480.0, 74.0, 22.0 ],
                    "text": "holes 0.2 $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-hole1",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 622.0, 506.0, 196.0, 20.0 ],
                    "text": "hole 1 (pos 0.2)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-hole2",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 760.0, 360.0, 18.0, 110.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-hole2",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 760.0, 480.0, 74.0, 22.0 ],
                    "text": "holes 0.3 $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-hole2",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 738.0, 504.0, 196.0, 20.0 ],
                    "text": "hole 2 (pos 0.3)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-hole3",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 820.0, 360.0, 18.0, 110.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-hole3",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 820.0, 480.0, 74.0, 22.0 ],
                    "text": "holes 0.4 $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-hole3",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 791.0, 550.0, 196.0, 20.0 ],
                    "text": "hole 3 (pos 0.4)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-hole4",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 880.0, 360.0, 18.0, 110.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-hole4",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 880.0, 480.0, 74.0, 22.0 ],
                    "text": "holes 0.5 $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-hole4",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 864.0, 506.0, 196.0, 20.0 ],
                    "text": "hole 4 (pos 0.5)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-hole5",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 940.0, 360.0, 18.0, 110.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-hole5",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 940.0, 480.0, 74.0, 22.0 ],
                    "text": "holes 0.6 $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-hole5",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 933.0, 565.0, 196.0, 20.0 ],
                    "text": "hole 5 (pos 0.6)"
                }
            },
            {
                "box": {
                    "floatoutput": 1,
                    "id": "obj-s-hole6",
                    "maxclass": "slider",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 1000.0, 360.0, 18.0, 110.0 ],
                    "size": 1.0
                }
            },
            {
                "box": {
                    "id": "obj-m-hole6",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1000.0, 480.0, 74.0, 22.0 ],
                    "text": "holes 0.7 $1"
                }
            },
            {
                "box": {
                    "id": "obj-l-hole6",
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 982.0, 528.0, 196.0, 20.0 ],
                    "text": "hole 6 (pos 0.7)"
                }
            },
            {
                "box": {
                    "id": "obj-l-holes",
                    "linecount": 2,
                    "maxclass": "comment",
                    "numinlets": 1,
                    "numoutlets": 0,
                    "patching_rect": [ 700.0, 330.0, 360.0, 33.0 ],
                    "text": "tone holes: open the topmost hole to shorten the pipe; the note glides while held"
                }
            },
            {
                "box": {
                    "id": "obj-lb",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "bang" ],
                    "patching_rect": [ 40.0, 60.0, 60.0, 22.0 ],
                    "text": "loadbang"
                }
            },
            {
                "box": {
                    "id": "obj-pak",
                    "maxclass": "newobj",
                    "numinlets": 6,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 700.0, 540.0, 90.0, 22.0 ],
                    "text": "pak f f f f f f"
                }
            },
            {
                "box": {
                    "id": "obj-x-top",
                    "maxclass": "newobj",
                    "numinlets": 6,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 515.0, 650.5, 1282.0, 22.0 ],
                    "text": "expr ($f6>0.)*0.7 + ($f6<=0.)*($f5>0.)*0.6 + ($f6<=0.)*($f5<=0.)*($f4>0.)*0.5 + ($f6<=0.)*($f5<=0.)*($f4<=0.)*($f3>0.)*0.4 + ($f6<=0.)*($f5<=0.)*($f4<=0.)*($f3<=0.)*($f2>0.)*0.3 + ($f6<=0.)*($f5<=0.)*($f4<=0.)*($f3<=0.)*($f2<=0.)*($f1>0.)*0.2"
                }
            },
            {
                "box": {
                    "id": "obj-x-xt",
                    "maxclass": "newobj",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 700.0, 720.0, 300.0, 22.0 ],
                    "text": "expr 2./3. + $f1/3."
                }
            },
            {
                "box": {
                    "id": "obj-m-tpos",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 700.0, 779.0, 190.0, 22.0 ],
                    "text": "touchpos $1"
                }
            },
            {
                "box": {
                    "attr": "ex3pos",
                    "id": "obj-11",
                    "maxclass": "attrui",
                    "numinlets": 1,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "parameter_enable": 0,
                    "patching_rect": [ 40.0, 130.0, 150.0, 22.0 ]
                }
            },
            {
                "box": {
                    "id": "obj-exmigrate-state",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 100.0, 40.0, 400.0, 22.0 ],
                    "text": "ex 1 pos 0.98, ex 1 stiff 8, ex 1 pressure 0, ex 1 mass 0"
                }
            },
            {
                "box": {
                    "id": "obj-pickmigrate-state",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 520.0, 20.0, 400.0, 22.0 ],
                    "text": "pickup 1 pos 0.25 0.5, pickup 2 pos 0.75 0.5"
                }
            },
            {
                "box": {
                    "id": "obj-12",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 907.0, 59.0, 84.0, 22.0 ],
                    "text": "getholes $1"
                }
            },
            {
                "box": {
                    "id": "obj-15",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 1948.0, 30.0, 71.0, 22.0 ],
                    "text": "fingering $1"
                }
            },
            {
                "box": {
                    "id": "obj-13",
                    "maxclass": "message",
                    "numinlets": 2,
                    "numoutlets": 1,
                    "outlettype": [ "" ],
                    "patching_rect": [ 193.0, 130.0, 51.0, 22.0 ],
                    "text": "getstate"
                }
            }
        ],
        "lines": [
            {
                "patchline": {
                    "destination": [ "obj-3", 0 ],
                    "source": [ "obj-1", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-5", 0 ],
                    "source": [ "obj-1", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-7", 1 ],
                    "source": [ "obj-10", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-11", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-12", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-13", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-15", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-17", 0 ],
                    "source": [ "obj-16", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-6", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-1", 0 ],
                    "source": [ "obj-7", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-14", 1 ],
                    "source": [ "obj-dec", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 2 ],
                    "source": [ "obj-dec", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 1 ],
                    "source": [ "obj-dec", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-exmigrate-state", 0 ]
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
                    "destination": [ "obj-dec", 0 ],
                    "order": 1,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-exmigrate-state", 0 ],
                    "order": 2,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pickmigrate-state", 0 ],
                    "order": 0,
                    "source": [ "obj-lb", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-m-hole1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-m-hole2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-m-hole3", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-m-hole4", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-m-hole5", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-dec", 0 ],
                    "source": [ "obj-m-hole6", 0 ]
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
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-regoff", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-regon", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-m-tpos", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-16", 0 ],
                    "source": [ "obj-modal", 2 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-7", 0 ],
                    "order": 1,
                    "source": [ "obj-modal", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-gainl", 0 ],
                    "order": 0,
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
                    "destination": [ "obj-x-top", 0 ],
                    "source": [ "obj-pak", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-modal", 0 ],
                    "source": [ "obj-pickmigrate-state", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-hole1", 0 ],
                    "order": 1,
                    "source": [ "obj-s-hole1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pak", 0 ],
                    "order": 0,
                    "source": [ "obj-s-hole1", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-hole2", 0 ],
                    "order": 0,
                    "source": [ "obj-s-hole2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pak", 1 ],
                    "order": 1,
                    "source": [ "obj-s-hole2", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-hole3", 0 ],
                    "order": 0,
                    "source": [ "obj-s-hole3", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pak", 2 ],
                    "order": 1,
                    "source": [ "obj-s-hole3", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-hole4", 0 ],
                    "order": 0,
                    "source": [ "obj-s-hole4", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pak", 3 ],
                    "order": 1,
                    "source": [ "obj-s-hole4", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-hole5", 0 ],
                    "order": 0,
                    "source": [ "obj-s-hole5", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pak", 4 ],
                    "order": 1,
                    "source": [ "obj-s-hole5", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-hole6", 0 ],
                    "order": 0,
                    "source": [ "obj-s-hole6", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-pak", 5 ],
                    "order": 1,
                    "source": [ "obj-s-hole6", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-4", 0 ],
                    "order": 0,
                    "source": [ "obj-s-mouth", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-mouth", 0 ],
                    "order": 1,
                    "source": [ "obj-s-mouth", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-regoff", 0 ],
                    "source": [ "obj-sel", 1 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-regon", 0 ],
                    "source": [ "obj-sel", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-sel", 0 ],
                    "source": [ "obj-t-reg", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-x-xt", 0 ],
                    "source": [ "obj-x-top", 0 ]
                }
            },
            {
                "patchline": {
                    "destination": [ "obj-m-tpos", 0 ],
                    "source": [ "obj-x-xt", 0 ]
                }
            }
        ],
        "autosave": 0
    }
}