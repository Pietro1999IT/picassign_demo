JOURNAL OF SCRIPTS:

  - aggregator.py ---> converts all .xlsx files into a unified csv with 		  preprocessing part, it is not able to 
			handle excels that are not with the correct names in the columns and in the sheets,
			or that does have empty rows and columns at the beginning, or that has not an assigned PIC,
			uniform all the PIC to be the same as the value in a column of legenda_pic given as input.

			#TODO: some PIC were not possible to uniform because of the particular name for causes like spaces, or were not assigned because belonged to different PICs uncorrelated, or because it needed others clarification (es: lightning expert, unclear if interior or exterior). Therefore 2153 useful rows were discarded (from 21754 to 19601)

  - visualization_csv.ipynb ---> visualize the output_file.csv containing all the
  data cleaned and perform some analysis and visualization like:
			control the frequency in finding the different PICs
  
